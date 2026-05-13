"""
common/models.py — модели данных и пресеты задач.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from enum import Enum


class SystemType(str, Enum):
    HARMONIC = "harmonic"
    NBODY = "nbody"


class MethodType(str, Enum):
    RK4 = "rk4"
    TRAPEZOID = "trapezoid"
    ADAMS4 = "adams4"
    AM2 = "am2"
    PECE = "pece"


class TaskRequest(BaseModel):
    system: SystemType
    method: MethodType = MethodType.RK4
    params: Dict[str, Any] = Field(default_factory=dict)
    y0: List[float]
    t_start: float = 0.0
    t_end: float = 10.0
    h: float = 0.01


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    STARTED = "STARTED"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class TaskResponse(BaseModel):
    task_id: str
    status: TaskStatus
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
