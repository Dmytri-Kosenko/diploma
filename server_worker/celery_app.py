"""
server_worker/celery_app.py

Celery worker — забирает задачи из Redis, вызывает C++ солвер,
возвращает результат обратно в Redis.

Запуск:
    celery -A server_worker.celery_app worker --loglevel=info --concurrency=4
"""

import os
import json
import subprocess
import tempfile
from celery import Celery

# Конфигурация Redis
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Путь к C++ солверу
SOLVER_PATH = os.getenv(
    "RK4_SOLVER_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "solver_cpp", "rk4_solver")
)

# Создаём Celery приложение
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
    result_expires=3600,           # результаты хранятся 1 час
    task_time_limit=300,           # таймаут 5 минут на задачу
    task_soft_time_limit=240,
    worker_prefetch_multiplier=1,  # по одной задаче за раз
)


@app.task(bind=True, name="solve_ode")
def solve_ode(self, task_data: dict) -> dict:
    """
    Celery-задача: решение системы ОДУ.
    
    1. Формирует JSON-запрос для C++ солвера
    2. Запускает rk4_solver как subprocess
    3. Парсит JSON-ответ и возвращает результат
    
    Args:
        task_data: словарь с полями system, params, y0, t_start, t_end, h
    
    Returns:
        dict с полями: system, dimension, n_steps, elapsed_ms, t, y
    """
    # Обновляем статус
    self.update_state(state="STARTED", meta={"system": task_data.get("system", "unknown")})
    
    # Формируем входные данные для C++ солвера
    solver_input = json.dumps({
        "system": task_data["system"],
        "params": task_data.get("params", {}),
        "y0": task_data["y0"],
        "t_start": task_data.get("t_start", 0.0),
        "t_end": task_data.get("t_end", 10.0),
        "h": task_data.get("h", 0.01),
    })
    
    try:
        # Запускаем C++ солвер
        result = subprocess.run(
            [SOLVER_PATH],
            input=solver_input,
            capture_output=True,
            text=True,
            timeout=250,  # чуть меньше task_time_limit
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Solver error (code {result.returncode}): {result.stderr}")
        
        # Парсим результат
        output = json.loads(result.stdout)
        
        return {
            "status": "success",
            "system": output.get("system", task_data["system"]),
            "dimension": output.get("dimension", len(task_data["y0"])),
            "n_steps": output.get("n_steps", 0),
            "elapsed_ms": output.get("elapsed_ms", 0),
            "t": output.get("t", []),
            "y": output.get("y", []),
        }
        
    except subprocess.TimeoutExpired:
        raise RuntimeError("Solver timeout: превышено время вычислений (250s)")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Ошибка парсинга ответа солвера: {e}")
    except FileNotFoundError:
        raise RuntimeError(
            f"C++ солвер не найден: {SOLVER_PATH}. "
            f"Скомпилируйте: g++ -O2 -std=c++17 -o rk4_solver rk4_solver.cpp"
        )
