"""
server_api/main.py — FastAPI сервер: API + раздача HTML.
"""

import os
import sys
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from celery.result import AsyncResult

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.models import TaskRequest, TaskResponse, TaskStatus
from server_worker.celery_app import app as celery_app, solve_ode

app = FastAPI(
    title="ODE Solver — Асинхронное решение систем ОДУ",
    version="2.0.0",
)


@app.post("/api/solve", response_model=TaskResponse)
async def submit_task(request: TaskRequest):
    task_data = {
        "system": request.system.value,
        "method": request.method.value,
        "params": request.params,
        "y0": request.y0,
        "t_start": request.t_start,
        "t_end": request.t_end,
        "h": request.h,
    }
    result = solve_ode.delay(task_data)
    return TaskResponse(task_id=result.id, status=TaskStatus.PENDING)


@app.get("/api/status/{task_id}", response_model=TaskResponse)
async def get_task_status(task_id: str):
    result = AsyncResult(task_id, app=celery_app)
    if result.state == "PENDING":
        return TaskResponse(task_id=task_id, status=TaskStatus.PENDING)
    elif result.state == "STARTED":
        return TaskResponse(task_id=task_id, status=TaskStatus.STARTED)
    elif result.state == "SUCCESS":
        return TaskResponse(task_id=task_id, status=TaskStatus.SUCCESS, result=result.result)
    elif result.state == "FAILURE":
        return TaskResponse(task_id=task_id, status=TaskStatus.FAILURE, error=str(result.info))
    else:
        return TaskResponse(task_id=task_id, status=TaskStatus.PENDING)


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "templates", "index.html"
    )
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())
