#!/bin/bash
# run_local.sh — Запуск проекта локально (без Docker)
#
# Предварительные требования:
#   1. Redis запущен на localhost:6379
#   2. pip install fastapi uvicorn celery redis pydantic
#   3. g++ установлен
#
# Использование: bash run_local.sh

set -e

echo "=========================================="
echo "  ODE Solver — локальный запуск"
echo "=========================================="

# 1. Компиляция C++ солвера
echo "[1/4] Компиляция C++ солвера..."
cd solver_cpp
g++ -O2 -std=c++17 -o rk4_solver rk4_solver.cpp
echo "      OK: solver_cpp/rk4_solver"
cd ..

# 2. Проверка Redis
echo "[2/4] Проверка Redis..."
if ! redis-cli ping > /dev/null 2>&1; then
    echo "      ОШИБКА: Redis не запущен!"
    echo "      Запустите: redis-server"
    echo "      Или: docker run -d -p 6379:6379 redis:7-alpine"
    exit 1
fi
echo "      OK: Redis отвечает"

# 3. Запуск Celery worker (фоновый процесс)
echo "[3/4] Запуск Celery worker..."
export RK4_SOLVER_PATH="$(pwd)/solver_cpp/rk4_solver"
export REDIS_URL="redis://localhost:6379/0"
celery -A server_worker.celery_app worker --loglevel=info --concurrency=2 &
CELERY_PID=$!
echo "      OK: Celery PID=$CELERY_PID"

# 4. Запуск FastAPI
echo "[4/4] Запуск FastAPI сервера..."
echo ""
echo "  Откройте в браузере: http://localhost:8000"
echo "  Swagger UI:          http://localhost:8000/docs"
echo ""
echo "  Нажмите Ctrl+C для остановки."
echo "=========================================="

trap "kill $CELERY_PID 2>/dev/null; echo 'Остановлено.'; exit" INT TERM
uvicorn server_api.main:app --host 0.0.0.0 --port 8000 --reload

kill $CELERY_PID 2>/dev/null
