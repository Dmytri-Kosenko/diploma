"""
server_api/main.py

Сервер 1: FastAPI + веб-интерфейс.
Принимает задачи от пользователя, отправляет их в Redis через Celery,
отслеживает статус и возвращает результаты.

Запуск:
    uvicorn server_api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from celery.result import AsyncResult

# Добавляем корневую директорию проекта в path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.models import TaskRequest, TaskResponse, TaskStatus, PRESET_SYSTEMS
from server_worker.celery_app import app as celery_app, solve_ode

app = FastAPI(
    title="ODE Solver — Асинхронное решение систем ОДУ",
    description="Веб-сервис для решения систем ОДУ методом Рунге-Кутты 4-го порядка",
    version="1.0.0",
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.post("/api/solve", response_model=TaskResponse)
async def submit_task(request: TaskRequest):
    """
    Отправить задачу на решение.
    
    Задача ставится в очередь Redis и обрабатывается Celery worker-ом.
    Возвращает task_id для отслеживания статуса.
    """
    task_data = {
        "system": request.system.value,
        "params": request.params,
        "y0": request.y0,
        "t_start": request.t_start,
        "t_end": request.t_end,
        "h": request.h,
    }
    
    # Отправляем в Celery
    result = solve_ode.delay(task_data)
    
    return TaskResponse(
        task_id=result.id,
        status=TaskStatus.PENDING,
    )


@app.get("/api/status/{task_id}", response_model=TaskResponse)
async def get_task_status(task_id: str):
    """
    Получить статус задачи по task_id.
    
    Возвращает текущий статус и результат (если задача завершена).
    """
    result = AsyncResult(task_id, app=celery_app)
    
    if result.state == "PENDING":
        return TaskResponse(task_id=task_id, status=TaskStatus.PENDING)
    elif result.state == "STARTED":
        return TaskResponse(task_id=task_id, status=TaskStatus.STARTED)
    elif result.state == "SUCCESS":
        return TaskResponse(
            task_id=task_id,
            status=TaskStatus.SUCCESS,
            result=result.result,
        )
    elif result.state == "FAILURE":
        return TaskResponse(
            task_id=task_id,
            status=TaskStatus.FAILURE,
            error=str(result.info),
        )
    else:
        return TaskResponse(task_id=task_id, status=TaskStatus.PENDING)


@app.get("/api/presets")
async def get_presets():
    """Получить список предустановленных систем."""
    return PRESET_SYSTEMS


# ============================================================================
# ВЕБ-ИНТЕРФЕЙС
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    """Главная страница с веб-интерфейсом."""
    html_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "templates", "index.html"
    )
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())
