# Асинхронное решение систем ОДУ методом Рунге-Кутты

Курсовая работа — клиент-серверная система для решения систем обыкновенных дифференциальных уравнений методом RK4.

## Архитектура

```
┌──────────────────────────────────────┐
│  Сервер 1: Веб-интерфейс + API       │
│  (FastAPI, Python)                    │
│  Приём задач → постановка в очередь   │
│  Опрос статуса → выдача результата    │
└──────────┬───────────────────────────┘
           │ Очередь задач (Redis)
┌──────────▼───────────────────────────┐
│  Сервер 2: Обработчик задач           │
│  (Celery, Python)                     │
│  Получение задачи → запуск            │
│    решателя C++ (метод RK4)           │
│  Возврат результата в хранилище       │
└──────────────────────────────────────┘
```

## Задачи

| Задача | Уравнения | Размерность | Время решения |
|--------|-----------|-------------|---------------|
| Гармонический осциллятор | x'' + ω²x = 0 | 2 | < 1 мс |
| Гравитационная задача N тел | Ньютоновское притяжение, O(N²) | 4N | 15–25 с (N=1000) |

## Быстрый запуск

### Через Docker (рекомендуется)

```bash
docker compose up --build
# Откройте http://localhost:8000
```

### Локально (Windows)

```powershell
# 1. Redis
docker run -d --name redis -p 6379:6379 redis:7-alpine

# 2. Подготовка
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 3. Компиляция решателя C++
cd solver_cpp
g++ -O2 -std=c++17 -o rk4_solver.exe rk4_solver.cpp
cd ..

# 4. Обработчик задач (отдельное окно PowerShell)
$env:REDIS_URL = "redis://localhost:6379/0"
$env:RK4_SOLVER_PATH = "$pwd\solver_cpp\rk4_solver.exe"
celery -A server_worker.celery_app worker --loglevel=info --pool=threads

# 5. Веб-сервер (отдельное окно PowerShell)
$env:REDIS_URL = "redis://localhost:6379/0"
uvicorn server_api.main:app --host 0.0.0.0 --port 8000 --reload
```

Откройте http://localhost:8000

## Структура проекта

```
coursework/
├── .gitignore
├── docker-compose.yml        # Оркестрация контейнеров
├── Dockerfile.api            # Образ веб-сервера
├── Dockerfile.worker         # Образ обработчика задач
├── requirements.txt          # Зависимости Python
├── run_local.sh              # Запуск на Linux/macOS
├── server_api/
│   └── main.py               # FastAPI: REST API + раздача HTML
├── server_worker/
│   └── celery_app.py         # Celery: задача решения ОДУ
├── solver_cpp/
│   └── rk4_solver.cpp        # C++: метод RK4, две задачи
├── common/
│   └── models.py             # Модели данных, пресеты задач
└── templates/
    └── index.html            # Веб-интерфейс с очередью задач
```

## Список литературы

1. Самарский А.А., Гулин А.В. Численные методы. — М.: Наука, 1989.
2. Бахвалов Н.С., Жидков Н.П., Кобельков Г.М. Численные методы. — М.: БИНОМ, 2003.
3. Хайрер Э., Нёрсетт С., Ваннер Г. Решение обыкновенных дифференциальных уравнений. — М.: Мир, 1990.
4. Гравитационная задача N тел — Википедия: https://ru.wikipedia.org/wiki/Гравитационная_задача_N_тел
5. Асинхронные задачи с FastAPI и Celery — Habr: https://habr.com/ru/articles/733452/
