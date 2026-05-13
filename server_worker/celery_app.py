"""
server_worker/celery_app.py

Celery worker — забирает задачи из Redis, вызывает C++ решатель,
возвращает результат.
"""

import os
import json
import subprocess
from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SOLVER_PATH = os.getenv(
    "SOLVER_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "solver_cpp", "solver")
)

app = Celery(
    "ode_solver",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Europe/Moscow",
    enable_utc=True,
    task_track_started=True,
    result_expires=3600,
    task_time_limit=300,
    task_soft_time_limit=240,
    worker_prefetch_multiplier=1,
)


@app.task(bind=True, name="solve_ode")
def solve_ode(self, task_data: dict) -> dict:
    self.update_state(state="STARTED", meta={"system": task_data.get("system", "unknown")})

    solver_input = json.dumps({
        "system": task_data["system"],
        "method": task_data.get("method", "rk4"),
        "params": task_data.get("params", {}),
        "y0": task_data["y0"],
        "t_start": task_data.get("t_start", 0.0),
        "t_end": task_data.get("t_end", 10.0),
        "h": task_data.get("h", 0.01),
    })

    try:
        result = subprocess.run(
            [SOLVER_PATH],
            input=solver_input,
            capture_output=True,
            text=True,
            timeout=250,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Solver error (code {result.returncode}): {result.stderr}")

        output = json.loads(result.stdout)

        return {
            "status": "success",
            "system": output.get("system", task_data["system"]),
            "method": output.get("method", task_data.get("method", "rk4")),
            "dimension": output.get("dimension", len(task_data["y0"])),
            "n_steps": output.get("n_steps", 0),
            "elapsed_ms": output.get("elapsed_ms", 0),
            "t": output.get("t", []),
            "y": output.get("y", []),
        }

    except subprocess.TimeoutExpired:
        raise RuntimeError("Solver timeout: превышено время вычислений (250s)")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Ошибка парсинга ответа решателя: {e}")
    except FileNotFoundError:
        raise RuntimeError(
            f"C++ решатель не найден: {SOLVER_PATH}. "
            f"Скомпилируйте: g++ -O2 -std=c++17 -o solver solver.cpp"
        )
