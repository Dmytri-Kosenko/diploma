"""
tests/test_poly.py — тесты полиномиальных задач для раздела ВКР.

Сценарии соответствуют требованиям из методики:
  1) все задачи решаются на отрезке [0, 1];
  2) используются шаги h = 0.2, 0.1, 0.05, 0.025;
  3) для методов 4-го порядка проверяются:
       - полиномиальная точность/аппроксимация на y_exact(x)=x^4;
       - порядок сходимости на y_exact(x)=x^5;
  4) для методов 2-го порядка проверяются:
       - полиномиальная точность/аппроксимация на y_exact(x)=x^2;
       - порядок сходимости на y_exact(x)=x^3;
  5) для каждой задачи считается E_max и E_L2;
  6) экспериментальный порядок считается по формуле:
       p_exp = log(E(h_i)/E(h_{i+1})) / log(h_i/h_{i+1});
  7) дополнительно строятся таблицы сравнения численного решения
       с точным аналитическим решением в узлах сетки.

В тестах используются две формы полиномической задачи:

1. Для проверки полиномиальной точности/аппроксимации:
       y' = n*x^(n-1),  y(0)=0,  y_exact(x)=x^n.
   Эта форма дает ошибку около машинного нуля на полиноме степени p
   для метода порядка p.

2. Для проверки сходимости по требованиям из методики:
       y' = n*x^(n-1) + y - x^n,  y(0)=0,  y_exact(x)=x^n.
   Эта форма зависит от y и лучше проверяет реальную реализацию метода.

Важно: если использовать вторую форму для теста «машинного нуля»,
методы Рунге-Кутты и прогноз-коррекции обычно дают не нулевую, а
асимптотически убывающую ошибку O(h^p). Поэтому по умолчанию
машинный ноль проверяется на первой форме.

Запуск:
    cd project
    python tests/test_poly.py

Результаты:
    tests/results_poly.csv
    tests/results_exact_solution_nodes.csv
    tests/graphs_poly_convergence.png  (если установлен matplotlib)
    tests/exact_solution_report.md  (отчет в стиле методички: график, затем таблица для каждого метода)
    tests/exact_solution_figures/*.png  (графики разности y_i - y_exact(x_i) для каждого метода)
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT / "solver_cpp"
SOLVER_SRC = SOLVER_DIR / "solver.cpp"
SOLVER = SOLVER_DIR / ("solver.exe" if sys.platform == "win32" else "solver")

T_START = 0.0
T_END = 1.0
STEPS = [0.2, 0.1, 0.05, 0.025]

FOURTH_ORDER_METHODS = ["rk4", "adams4", "pece"]
SECOND_ORDER_METHODS = ["trapezoid", "am2"]
ALL_METHODS = FOURTH_ORDER_METHODS + SECOND_ORDER_METHODS

METHOD_NAMES = {
    "rk4": "Рунге-Кутта 4",
    "adams4": "Адамс-Башфорт 4",
    "pece": "Прогноз-коррекция AB4-AM4",
    "trapezoid": "Метод трапеций",
    "am2": "Адамс-Моултон 2",
}

METHOD_ORDERS = {
    "rk4": 4,
    "adams4": 4,
    "pece": 4,
    "trapezoid": 2,
    "am2": 2,
}

# Для тестов на «машинную точность» нельзя требовать ровно 1e-16,
# потому что часть методов решает неявное уравнение итерационно.
APPROX_TOL = 1e-9
# False — использовать y' = n*x^(n-1) для машинного нуля.
# True — использовать форму из скриншотов y' = n*x^(n-1)+y-x^n; тогда
#        для методов 4-го порядка ошибка будет убывать, но не будет машинным нулем.
APPROXIMATION_FORCED = False
ORDER_TOL_REL = 0.15  # критерий для последней пары шагов: отклонение не более 15%


@dataclass
class Row:
    table: str
    test: str
    method: str
    degree: int
    h: float
    n_steps: int
    e_max: float
    e_l2: float
    ratio: Optional[float]
    p_exp: Optional[float]
    p_theory: int
    elapsed_ms: float
    status: str


@dataclass
class ExactNodeRow:
    """Подробная строка сравнения с точным решением в одном узле сетки."""
    table: str
    method: str
    degree: int
    h: float
    node_index: int
    x: float
    y_num: float
    y_exact: float
    abs_error: float


def ensure_solver_built() -> None:
    """Собрать C++ решатель.

    Для тестов ВКР бинарный файл пересобирается при каждом запуске.
    Это защищает от частой ошибки на Windows: в папке solver_cpp остается
    старый solver.exe, который новыми тестами уже не поддерживается.
    """
    compiler = os.environ.get("CXX", "g++")

    # Удаляем старый бинарник: на Windows он может быть новее solver.cpp,
    # но собран по старой версии и завершаться без диагностического вывода.
    if SOLVER.exists():
        try:
            SOLVER.unlink()
        except OSError:
            pass

    cmd = [compiler, "-O2", "-std=c++17"]
    if sys.platform == "win32":
        # Статическая линковка снижает риск ошибки запуска из-за отсутствующих DLL MinGW.
        cmd += ["-static", "-static-libgcc", "-static-libstdc++"]
    cmd += ["-o", str(SOLVER), str(SOLVER_SRC)]

    print(f"Сборка решателя: {' '.join(cmd)}")
    try:
        build = subprocess.run(
            cmd,
            check=False,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Не найден компилятор g++. Установите MinGW-w64/MSYS2 или укажите компилятор через переменную CXX.\n"
            "Пример: set CXX=g++"
        ) from exc

    if build.returncode != 0:
        raise RuntimeError(
            "Не удалось собрать solver.cpp.\n"
            f"Код возврата: {build.returncode}\n"
            f"STDOUT:\n{build.stdout}\n"
            f"STDERR:\n{build.stderr}\n"
        )

def exact_value(x: float, degree: int) -> float:
    return x ** degree


def solve(method: str, degree: int, h: float, forced: bool) -> dict:
    """Запустить C++ solver для полиномиальной задачи."""
    payload = {
        "system": "poly",
        "method": method,
        "params": {"degree": degree, "forced": 1 if forced else 0},
        "t_start": T_START,
        "t_end": T_END,
        "h": h,
        "y0": [0.0],
    }
    proc = subprocess.run(
        [str(SOLVER)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "solver завершился с ошибкой.\n"
            f"Метод: {method}\n"
            f"Код возврата: {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}\n"
            f"Входные данные: {payload}\n\n"
            "Что проверить: удалите solver_cpp\\solver.exe и запустите тест еще раз; "
            "убедитесь, что установлен актуальный g++ из MinGW-w64/MSYS2."
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"solver вернул некорректный JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ) from exc

def compute_errors(result: dict, degree: int) -> tuple[float, float]:
    """Вернуть E_max и E_L2."""
    e_max = 0.0
    sum_sq = 0.0
    ts = result["t"]
    ys = result["y"]
    for t, y_vec in zip(ts, ys):
        err = abs(float(y_vec[0]) - exact_value(float(t), degree))
        e_max = max(e_max, err)
        sum_sq += err * err
    e_l2 = math.sqrt(sum_sq / len(ts)) if ts else float("nan")
    return e_max, e_l2


def header(title: str) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def fmt_float(value: Optional[float], width: int = 12, precision: int = 4) -> str:
    if value is None:
        return "—".rjust(width)
    if value == 0:
        return f"{0:.{precision}e}".rjust(width)
    return f"{value:.{precision}e}".rjust(width)


def fmt_plain(value: Optional[float], width: int = 8, precision: int = 3) -> str:
    if value is None:
        return "—".rjust(width)
    return f"{value:.{precision}f}".rjust(width)


def print_problem(degree: int, forced: bool) -> None:
    if forced:
        print(f"Дифференциальное уравнение: y' = {degree}x^{degree-1} + y - x^{degree}")
    else:
        print(f"Дифференциальное уравнение: y' = {degree}x^{degree-1}")
    print("Начальное условие: y(0) = 0")
    print(f"Точное решение: y_exact(x) = x^{degree}")
    print(f"Отрезок интегрирования: [{T_START:g}, {T_END:g}]")
    print(f"Шаги: {', '.join(str(h) for h in STEPS)}")


def run_approximation_test(table_name: str, methods: Iterable[str], degree: int) -> list[Row]:
    """Тест порядка аппроксимации: на полиноме степени p ошибка должна быть около нуля."""
    rows: list[Row] = []
    header(table_name)
    print_problem(degree, forced=APPROXIMATION_FORCED)
    print("\nОжидаемый результат: E_max и E_L2 должны быть близки к машинной точности.")
    print()
    print(f"{'Метод':<32} {'h':>8} {'Шагов':>7} {'E_max':>14} {'E_L2':>14} {'Время, мс':>12} {'Статус':>10}")
    print("-" * 110)

    for method in methods:
        for h in STEPS:
            result = solve(method, degree, h, forced=APPROXIMATION_FORCED)
            e_max, e_l2 = compute_errors(result, degree)
            status = "OK" if e_max <= APPROX_TOL else "CHECK"
            rows.append(Row(
                table=table_name,
                test="approximation",
                method=method,
                degree=degree,
                h=h,
                n_steps=int(result["n_steps"]),
                e_max=e_max,
                e_l2=e_l2,
                ratio=None,
                p_exp=None,
                p_theory=METHOD_ORDERS[method],
                elapsed_ms=float(result["elapsed_ms"]),
                status=status,
            ))
            print(
                f"{METHOD_NAMES[method]:<32} {h:>8.3f} {int(result['n_steps']):>7} "
                f"{e_max:>14.4e} {e_l2:>14.4e} {float(result['elapsed_ms']):>12.3f} {status:>10}"
            )
        print("-" * 110)
    return rows


def run_convergence_test(table_name: str, methods: Iterable[str], degree: int, expected_order: int) -> list[Row]:
    """Тест порядка сходимости: на полиноме степени p+1 ошибка должна убывать как O(h^p)."""
    rows: list[Row] = []
    header(table_name)
    print_problem(degree, forced=True)
    print(f"\nОжидаемый результат: E(h) убывает как O(h^{expected_order}), p_exp близок к {expected_order}.")
    print()
    print(
        f"{'Метод':<32} {'h':>8} {'Шагов':>7} {'E_max':>14} {'E_L2':>14} "
        f"{'E_i/E_{i+1}':>14} {'p_exp':>9} {'p':>4} {'Статус':>10}"
    )
    print("-" * 120)

    for method in methods:
        prev_e: Optional[float] = None
        prev_h: Optional[float] = None
        for h in STEPS:
            result = solve(method, degree, h, forced=True)
            e_max, e_l2 = compute_errors(result, degree)

            ratio: Optional[float] = None
            p_exp: Optional[float] = None
            if prev_e is not None and prev_h is not None and e_max > 0 and prev_e > 0:
                ratio = prev_e / e_max
                p_exp = math.log(prev_e / e_max) / math.log(prev_h / h)

            if p_exp is None:
                status = "—"
            elif h != STEPS[-1]:
                # На крупных шагах многошаговые методы еще могут находиться вне
                # асимптотической области сходимости, поэтому эти пары оставляем
                # как информационные. Критерий прохождения применяем к последней
                # паре шагов 0.05 -> 0.025.
                status = "INFO"
            else:
                status = "OK" if abs(p_exp - expected_order) <= ORDER_TOL_REL * expected_order else "CHECK"

            rows.append(Row(
                table=table_name,
                test="convergence",
                method=method,
                degree=degree,
                h=h,
                n_steps=int(result["n_steps"]),
                e_max=e_max,
                e_l2=e_l2,
                ratio=ratio,
                p_exp=p_exp,
                p_theory=expected_order,
                elapsed_ms=float(result["elapsed_ms"]),
                status=status,
            ))

            print(
                f"{METHOD_NAMES[method]:<32} {h:>8.3f} {int(result['n_steps']):>7} "
                f"{e_max:>14.4e} {e_l2:>14.4e} "
                f"{fmt_plain(ratio, 14, 3)} {fmt_plain(p_exp, 9, 3)} {expected_order:>4} {status:>10}"
            )
            prev_e, prev_h = e_max, h
        print("-" * 120)
    return rows


def collect_exact_node_rows(table_name: str, method: str, degree: int, h: float, result: dict) -> list[ExactNodeRow]:
    """Сформировать подробные строки сравнения y_num и y_exact по всем узлам сетки."""
    node_rows: list[ExactNodeRow] = []
    for i, (t, y_vec) in enumerate(zip(result["t"], result["y"])):
        x = float(t)
        y_num = float(y_vec[0])
        y_exact = exact_value(x, degree)
        node_rows.append(ExactNodeRow(
            table=table_name,
            method=method,
            degree=degree,
            h=h,
            node_index=i,
            x=x,
            y_num=y_num,
            y_exact=y_exact,
            abs_error=abs(y_num - y_exact),
        ))
    return node_rows


def value_at_node(result: dict, x_need: float) -> float:
    """Вернуть численное значение в узле x_need.

    Используется округление, потому что значения сетки могут иметь
    незначительные погрешности двоичного представления.
    """
    best_i = min(range(len(result["t"])), key=lambda i: abs(float(result["t"][i]) - x_need))
    if abs(float(result["t"][best_i]) - x_need) > 1e-10:
        raise RuntimeError(f"В сетке не найден узел x={x_need}")
    return float(result["y"][best_i][0])


def format_table_value(value: float, digits: int = 8) -> str:
    """Компактный формат чисел для таблиц ВКР."""
    if abs(value) < 1e-14:
        return "0"
    if abs(value) >= 1e5 or abs(value) < 1e-5:
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")




def format_error_value(value: float) -> str:
    """Формат для строк погрешности: всегда сохраняет малые значения."""
    if abs(value) < 1e-14:
        return "0"
    return f"{value:.4e}"


def write_exact_difference_graph(
    method: str,
    degree: int,
    results_by_h: dict[float, dict],
    figure_no: str,
    output_dir: Path,
) -> Optional[Path]:
    """Построить график разности y_i - y_exact(x_i) для нескольких сеток."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"fig_{figure_no.replace('.', '_')}_{method}_exact_difference.png"

    plt.figure(figsize=(8, 5))
    for h in STEPS:
        result = results_by_h[h]
        xs = [float(x) for x in result["t"]]
        diffs = [float(y[0]) - exact_value(float(x), degree) for x, y in zip(result["t"], result["y"])]
        plt.plot(xs, diffs, marker=".", linewidth=1.3, label=f"h = {h:g}")

    plt.axhline(0.0, linewidth=1)
    plt.xlabel("x")
    plt.ylabel(r"$y_i - y_{exact}(x_i)$")
    plt.title(f"{METHOD_NAMES[method]}: разность численного и точного решения")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    return out_path


def build_exact_method_table(method: str, degree: int, results_by_h: dict[float, dict]) -> tuple[list[str], list[list[str]]]:
    """Сформировать таблицу вида: x, точное решение, h=0.2, h=0.1, ..."""
    base_h = STEPS[0]
    base_result = results_by_h[base_h]
    common_xs = [float(x) for x in base_result["t"]]

    headers = ["x", "Точное решение"] + [f"h = {h:g}" for h in STEPS]
    rows: list[list[str]] = []

    for x in common_xs:
        row = [format_table_value(x, 3), format_table_value(exact_value(x, degree), 8)]
        for h in STEPS:
            row.append(format_table_value(value_at_node(results_by_h[h], x), 8))
        rows.append(row)

    max_row = [r"Max |y_i - y(x_i)|", ""]
    for h in STEPS:
        e_max, _ = compute_errors(results_by_h[h], degree)
        max_row.append(format_error_value(e_max))
    rows.append(max_row)
    return headers, rows


def print_markdown_like_table(headers: list[str], rows: list[list[str]]) -> None:
    """Вывести таблицу в консоль в простом виде, удобном для копирования."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    header_line = " | ".join(headers[i].center(widths[i]) for i in range(len(headers)))
    sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
    print(header_line)
    print(sep_line)
    for row in rows:
        print(" | ".join(row[i].rjust(widths[i]) for i in range(len(headers))))


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    def esc(value: str) -> str:
        return value.replace("|", r"\|")

    lines = []
    lines.append("| " + " | ".join(esc(h) for h in headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(esc(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_exact_solution_methodic_report(report_blocks: list[dict]) -> Optional[Path]:
    """Сохранить отдельный Markdown-отчет с рисунками и таблицами по каждому методу."""
    if not report_blocks:
        return None

    out_path = Path(__file__).with_name("exact_solution_report.md")
    lines: list[str] = []
    lines.append("# Сравнение численных методов с точным аналитическим решением")
    lines.append("")
    lines.append("Все задачи решались на отрезке интегрирования `[0, 1]` для шагов `h = 0.2, 0.1, 0.05, 0.025`. Для каждого метода сначала приведен график разности `y_i - y_exact(x_i)` для нескольких сеток, затем таблица значений численного интегрирования в узлах сетки с шагом `h = 0.2` и максимальная погрешность для всех использованных шагов.")
    lines.append("")

    for block in report_blocks:
        lines.append(f"## {block['section_title']}")
        lines.append("")
        lines.append(f"Дифференциальное уравнение: `{block['equation']}`")
        lines.append("")
        lines.append("Начальное условие: `y(0) = 0`")
        lines.append("")
        lines.append(f"Точное решение: `y_exact(x) = x^{block['degree']}`")
        lines.append("")
        if block.get("figure_path"):
            rel = Path(block["figure_path"]).relative_to(Path(__file__).parent).as_posix()
            lines.append(f"**Рисунок {block['figure_no']} — График разности `y_i - y_exact(x_i)` для метода {block['method_name']}**")
            lines.append("")
            lines.append(f"![Рисунок {block['figure_no']}]({rel})")
            lines.append("")
        else:
            lines.append(f"**Рисунок {block['figure_no']} не построен, так как не установлен matplotlib.**")
            lines.append("")
        lines.append(f"**Таблица {block['table_no']} — Результаты численного интегрирования методом {block['method_name']}**")
        lines.append("")
        lines.append(markdown_table(block["headers"], block["rows"]))
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_exact_solution_test(
    table_name: str,
    methods: Iterable[str],
    degree: int,
    expected_order: int,
    forced: bool = True,
    table_start_no: int = 5,
    figure_start_no: int = 5,
) -> tuple[list[Row], list[ExactNodeRow], list[dict]]:
    """Тест сравнения с аналитическим решением в стиле методички.

    Для каждого метода:
      1) строится график разности y_i - y_exact(x_i) для всех шагов;
      2) выводится таблица значений: x, точное решение, численные решения
         для h = 0.2, 0.1, 0.05, 0.025;
      3) в последней строке таблицы выводится Max |y_i - y(x_i)|.
    """
    rows: list[Row] = []
    node_rows: list[ExactNodeRow] = []
    report_blocks: list[dict] = []
    graph_dir = Path(__file__).with_name("exact_solution_figures")

    header(table_name)
    print_problem(degree, forced=forced)
    print(
        "\nФормат вывода соответствует методическим примерам: для каждого метода "
        "сначала формируется график разности y_i - y_exact(x_i), затем таблица результатов."
    )

    method_index = 0
    for method in methods:
        method_index += 1
        figure_no = f"{figure_start_no}.{method_index}"
        table_no = f"{table_start_no}.{method_index}"
        section_title = f"{method_index}. {METHOD_NAMES[method]}"

        print("\n" + "-" * 110)
        print(section_title)
        print("-" * 110)

        results_by_h: dict[float, dict] = {}
        for h in STEPS:
            result = solve(method, degree, h, forced=forced)
            results_by_h[h] = result
            e_max, e_l2 = compute_errors(result, degree)
            status = "OK" if math.isfinite(e_max) and math.isfinite(e_l2) else "CHECK"

            rows.append(Row(
                table=table_name,
                test="exact_solution",
                method=method,
                degree=degree,
                h=h,
                n_steps=int(result["n_steps"]),
                e_max=e_max,
                e_l2=e_l2,
                ratio=None,
                p_exp=None,
                p_theory=expected_order,
                elapsed_ms=float(result["elapsed_ms"]),
                status=status,
            ))
            node_rows.extend(collect_exact_node_rows(table_name, method, degree, h, result))

        figure_path = write_exact_difference_graph(method, degree, results_by_h, figure_no, graph_dir)
        if figure_path:
            print(f"Рисунок {figure_no} — график разности y_i - y_exact(x_i): {figure_path}")
        else:
            print(f"Рисунок {figure_no} не построен: matplotlib не установлен.")

        headers, table_rows = build_exact_method_table(method, degree, results_by_h)
        print(f"\nТаблица {table_no} — Результаты численного интегрирования методом {METHOD_NAMES[method]}")
        print_markdown_like_table(headers, table_rows)

        if forced:
            equation = f"y' = {degree}x^{degree - 1} + y - x^{degree}"
        else:
            equation = f"y' = {degree}x^{degree - 1}"
        report_blocks.append({
            "section_title": section_title,
            "method": method,
            "method_name": METHOD_NAMES[method],
            "degree": degree,
            "equation": equation,
            "figure_no": figure_no,
            "table_no": table_no,
            "figure_path": str(figure_path) if figure_path else "",
            "headers": headers,
            "rows": table_rows,
        })

    return rows, node_rows, report_blocks


def write_csv(rows: list[Row]) -> Path:
    out_path = Path(__file__).with_name("results_poly.csv")
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "table", "test", "method", "method_name", "degree", "h", "n_steps",
                "e_max", "e_l2", "ratio", "p_exp", "p_theory", "elapsed_ms", "status",
            ],
            delimiter=";",
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "table": r.table,
                "test": r.test,
                "method": r.method,
                "method_name": METHOD_NAMES[r.method],
                "degree": r.degree,
                "h": r.h,
                "n_steps": r.n_steps,
                "e_max": f"{r.e_max:.17e}",
                "e_l2": f"{r.e_l2:.17e}",
                "ratio": "" if r.ratio is None else f"{r.ratio:.17e}",
                "p_exp": "" if r.p_exp is None else f"{r.p_exp:.17e}",
                "p_theory": r.p_theory,
                "elapsed_ms": f"{r.elapsed_ms:.6f}",
                "status": r.status,
            })
    return out_path


def write_exact_nodes_csv(node_rows: list[ExactNodeRow]) -> Optional[Path]:
    if not node_rows:
        return None
    out_path = Path(__file__).with_name("results_exact_solution_nodes.csv")
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "table", "method", "method_name", "degree", "h", "node_index",
                "x", "y_num", "y_exact", "abs_error",
            ],
            delimiter=";",
        )
        writer.writeheader()
        for r in node_rows:
            writer.writerow({
                "table": r.table,
                "method": r.method,
                "method_name": METHOD_NAMES[r.method],
                "degree": r.degree,
                "h": r.h,
                "node_index": r.node_index,
                "x": f"{r.x:.17e}",
                "y_num": f"{r.y_num:.17e}",
                "y_exact": f"{r.y_exact:.17e}",
                "abs_error": f"{r.abs_error:.17e}",
            })
    return out_path


def write_exact_graphs(node_rows: list[ExactNodeRow]) -> list[Path]:
    if not node_rows:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    out_paths: list[Path] = []
    # Для графика берем шаг h=0.1: точек достаточно, а линии не перегружены.
    graph_h = 0.1
    graph_specs = [
        ("graphs_exact_solution_4_order.png", FOURTH_ORDER_METHODS, 5, "Сравнение с точным решением для методов 4-го порядка"),
        ("graphs_exact_solution_2_order.png", SECOND_ORDER_METHODS, 3, "Сравнение с точным решением для методов 2-го порядка"),
    ]

    for filename, methods, degree, title in graph_specs:
        data = [r for r in node_rows if r.degree == degree and abs(r.h - graph_h) < 1e-12]
        if not data:
            continue
        out_path = Path(__file__).with_name(filename)
        plt.figure(figsize=(10, 6))

        exact_points = sorted(
            {r.x: r.y_exact for r in data if r.method == methods[0]}.items(),
            key=lambda item: item[0],
        )
        if exact_points:
            plt.plot(
                [x for x, _ in exact_points],
                [y for _, y in exact_points],
                marker="o",
                linewidth=2,
                label="Точное решение",
            )

        for method in methods:
            method_points = sorted([r for r in data if r.method == method], key=lambda r: r.x)
            if not method_points:
                continue
            plt.plot(
                [r.x for r in method_points],
                [r.y_num for r in method_points],
                marker=".",
                linewidth=1.5,
                label=METHOD_NAMES[method],
            )

        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"{title}, h={graph_h}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        out_paths.append(out_path)

    return out_paths


def write_graph(rows: list[Row]) -> Optional[Path]:
    convergence_rows = [r for r in rows if r.test == "convergence" and r.e_max > 0]
    if not convergence_rows:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    out_path = Path(__file__).with_name("graphs_poly_convergence.png")

    plt.figure(figsize=(10, 6))
    for method in ALL_METHODS:
        data = [r for r in convergence_rows if r.method == method]
        if not data:
            continue
        hs = [r.h for r in data]
        errs = [r.e_max for r in data]
        plt.loglog(hs, errs, marker="o", linewidth=2, label=f"{METHOD_NAMES[method]}, p={METHOD_ORDERS[method]}")

    plt.xlabel("Шаг h")
    plt.ylabel("Максимальная погрешность E_max")
    plt.title("Проверка порядка сходимости на полиномиальных задачах")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.gca().invert_xaxis()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def print_summary(rows: list[Row]) -> None:
    header("СВОДКА ДЛЯ ВКР")
    print("Таблица 1 — Проверка порядка аппроксимации методов 4-го порядка, y_exact=x^4")
    print("Таблица 2 — Проверка порядка сходимости методов 4-го порядка, y_exact=x^5")
    print("Таблица 3 — Проверка порядка аппроксимации методов 2-го порядка, y_exact=x^2")
    print("Таблица 4 — Проверка порядка сходимости методов 2-го порядка, y_exact=x^3")
    print("Таблица 5 — Сравнение с точным решением для методов 4-го порядка, y_exact=x^5")
    print("Таблица 6 — Сравнение с точным решением для методов 2-го порядка, y_exact=x^3")
    print()
    print(f"{'Метод':<32} {'Теор. порядок':>14} {'p_exp на 0.05→0.025':>20} {'Вывод':>12}")
    print("-" * 90)
    for method in ALL_METHODS:
        conv = [r for r in rows if r.method == method and r.test == "convergence" and r.p_exp is not None]
        last = conv[-1].p_exp if conv else None
        p = METHOD_ORDERS[method]
        conclusion = "подтвержден" if last is not None and abs(last - p) <= ORDER_TOL_REL * p else "проверить"
        print(f"{METHOD_NAMES[method]:<32} {p:>14} {fmt_plain(last, 20, 3)} {conclusion:>12}")


def main() -> int:
    ensure_solver_built()

    rows: list[Row] = []
    rows += run_approximation_test(
        "Таблица 1 — Проверка порядка аппроксимации методов 4-го порядка",
        FOURTH_ORDER_METHODS,
        degree=4,
    )
    rows += run_convergence_test(
        "Таблица 2 — Проверка порядка сходимости методов 4-го порядка",
        FOURTH_ORDER_METHODS,
        degree=5,
        expected_order=4,
    )
    rows += run_approximation_test(
        "Таблица 3 — Проверка порядка аппроксимации методов 2-го порядка",
        SECOND_ORDER_METHODS,
        degree=2,
    )
    rows += run_convergence_test(
        "Таблица 4 — Проверка порядка сходимости методов 2-го порядка",
        SECOND_ORDER_METHODS,
        degree=3,
        expected_order=2,
    )

    exact_node_rows: list[ExactNodeRow] = []
    exact_report_blocks: list[dict] = []

    exact_rows, node_rows, report_blocks = run_exact_solution_test(
        "Таблица 5 — Сравнение с точным решением для методов 4-го порядка",
        FOURTH_ORDER_METHODS,
        degree=5,
        expected_order=4,
        forced=True,
        table_start_no=5,
        figure_start_no=5,
    )
    rows += exact_rows
    exact_node_rows += node_rows
    exact_report_blocks += report_blocks

    exact_rows, node_rows, report_blocks = run_exact_solution_test(
        "Таблица 6 — Сравнение с точным решением для методов 2-го порядка",
        SECOND_ORDER_METHODS,
        degree=3,
        expected_order=2,
        forced=True,
        table_start_no=6,
        figure_start_no=6,
    )
    rows += exact_rows
    exact_node_rows += node_rows
    exact_report_blocks += report_blocks

    csv_path = write_csv(rows)
    exact_csv_path = write_exact_nodes_csv(exact_node_rows)
    exact_report_path = write_exact_solution_methodic_report(exact_report_blocks)
    graph_path = write_graph(rows)
    print_summary(rows)

    print(f"\nCSV со сводными результатами сохранен: {csv_path}")
    if exact_csv_path:
        print(f"CSV с узловым сравнением y_num и y_exact сохранен: {exact_csv_path}")
    if exact_report_path:
        print(f"Отчет со сравнением с точным решением сохранен: {exact_report_path}")
    if graph_path:
        print(f"График сходимости сохранен: {graph_path}")
    else:
        print("График сходимости не построен: matplotlib не установлен.")

    # Скрипт не завершает работу ошибкой при CHECK, чтобы не мешать сбору таблиц для ВКР.
    # Столбец 'Статус' показывает места, которые нужно перепроверить.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
