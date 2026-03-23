"""
common/models.py — модели данных и пресеты задач.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from enum import Enum
import math
import random


class SystemType(str, Enum):
    HARMONIC = "harmonic"
    NBODY = "nbody"


class TaskRequest(BaseModel):
    system: SystemType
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


def _make_nbody_y0(N, seed=42):
    """Генерация начальных условий для N тел: кольцо с малым разбросом."""
    rng = random.Random(seed)
    y0 = []
    for i in range(N):
        angle = 2 * math.pi * i / N + rng.gauss(0, 0.1)
        r = 2.0 + rng.gauss(0, 0.3)
        v = 0.3
        y0 += [r * math.cos(angle), r * math.sin(angle),
               -v * math.sin(angle), v * math.cos(angle)]
    return y0


PRESET_SYSTEMS = {
    "harmonic_simple": {
        "name": "Гармонический осциллятор",
        "description": "x'' + ω²x = 0 — решается мгновенно, есть аналитическое решение",
        "system": "harmonic",
        "params": {"omega": 2.0},
        "y0": [1.0, 0.0],
        "t_start": 0.0,
        "t_end": 10.0,
        "h": 0.01,
        "var_names": ["x(t)", "v(t)"],
    },
    "nbody_small": {
        "name": "10 тел (быстро)",
        "description": "Гравитационная задача 10 тел — 40 уравнений, < 1 с",
        "system": "nbody",
        "params": {"N": 10, "G": 1.0, "eps": 0.05},
        "y0": _make_nbody_y0(10),
        "t_start": 0.0,
        "t_end": 10.0,
        "h": 0.005,
        "var_names": ["x₀", "y₀", "x₁", "y₁"],
    },
    "nbody_heavy": {
        "name": "1000 тел (тяжёлая)",
        "description": "Гравитационная задача 1000 тел — 4000 уравнений, ~15-25 с",
        "system": "nbody",
        "params": {"N": 1000, "G": 0.005, "eps": 0.05},
        "y0": _make_nbody_y0(1000),
        "t_start": 0.0,
        "t_end": 5.0,
        "h": 0.01,
        "var_names": ["x₀", "y₀", "x₁", "y₁"],
    },
}
