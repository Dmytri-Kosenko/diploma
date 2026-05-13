"""
tests/test_research.py — Исследование эффективности методов на двух задачах.

Задачи:
  1. Гармонический осциллятор (точное решение: x(t) = cos(ωt))
  2. Гравитационная задача N тел (точные решения Кеплера и Лагранжа)

Для каждой задачи все 5 методов сравниваются по:
  - отклонению от точного решения (координаты)
  - времени вычислений
  - сохранению инвариантов (энергия, момент)

Запуск:
    cd diploma
    python tests/test_research.py
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOLVER = ROOT / "solver_cpp" / ("solver.exe" if sys.platform == "win32" else "solver")
FIG_DIR = Path(__file__).with_name("research_figures")
FIG_DIR.mkdir(exist_ok=True)

METHODS = ["rk4", "adams4", "pece", "trapezoid", "am2"]
METHOD_NAMES = {
    "rk4": "Рунге-Кутта 4",
    "adams4": "Адамс-Башфорт 4",
    "pece": "Прогноз-коррекция",
    "trapezoid": "Трапеции",
    "am2": "Адамс-Мултон 2",
}
COLORS = {
    "rk4": "#2980b9", "adams4": "#8e44ad",
    "pece": "#27ae60", "trapezoid": "#c0392b", "am2": "#d4a017",
}
MARKERS = {"rk4": "o", "adams4": "^", "pece": "D", "trapezoid": "s", "am2": "v"}

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def solve(system, method, params, y0, t_end, h):
    payload = {
        "system": system, "method": method, "params": params,
        "t_start": 0, "t_end": t_end, "h": h, "y0": y0,
    }
    proc = subprocess.run(
        [str(SOLVER)], input=json.dumps(payload),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Solver error ({method}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def header(title):
    print("\n" + "=" * 90)
    print(f"  {title}")
    print("=" * 90)


def divider():
    print("  " + "-" * 86)


# ====================================================================
#  ИССЛЕДОВАНИЕ 1: Гармонический осциллятор — все методы
# ====================================================================
def research_harmonic():
    header("ИССЛЕДОВАНИЕ 1: Гармонический осциллятор")
    print()
    print("  Задача: x'' + ω²x = 0,  x(0)=1, v(0)=0,  ω=2")
    print("  Точное решение: x(t) = cos(2t), v(t) = -2·sin(2t)")
    print()

    omega = 2.0
    y0 = [1.0, 0.0]

    # ------ 1a: Сравнение при одном шаге ------
    print("  1a. Сравнение всех методов (h=0.01, t∈[0, 20])")
    print()
    t_end = 20.0
    h = 0.01

    print(f"  {'Метод':<24} {'Max|Δx|':>12} {'Max|Δv|':>12} "
          f"{'Время,мс':>10} {'Шагов':>8}")
    divider()

    res_data = {}
    for m in METHODS:
        d = solve("harmonic", m, {"omega": omega}, y0, t_end, h)
        res_data[m] = d
        max_dx = max(abs(d["y"][i][0] - math.cos(omega*d["t"][i]))
                     for i in range(len(d["t"])))
        max_dv = max(abs(d["y"][i][1] - (-omega*math.sin(omega*d["t"][i])))
                     for i in range(len(d["t"])))
        print(f"  {METHOD_NAMES[m]:<24} {max_dx:>12.4e} {max_dv:>12.4e} "
              f"{d['elapsed_ms']:>10.3f} {d['n_steps']:>8}")

    # ------ 1b: Зависимость точности от шага ------
    print()
    print("  1b. Зависимость точности от шага (t∈[0, 10])")
    print()
    t_end_conv = 10.0
    steps_h = [0.1, 0.05, 0.025, 0.0125, 0.00625]

    conv_data = {m: {"h": [], "err": [], "time": []} for m in METHODS}

    print(f"  {'h':>8}", end="")
    for m in METHODS:
        print(f"  {METHOD_NAMES[m][:12]:>12}", end="")
    print()
    divider()

    for h in steps_h:
        print(f"  {h:>8.5f}", end="")
        for m in METHODS:
            d = solve("harmonic", m, {"omega": omega}, y0, t_end_conv, h)
            err = max(abs(d["y"][i][0] - math.cos(omega*d["t"][i]))
                      for i in range(len(d["t"])))
            conv_data[m]["h"].append(h)
            conv_data[m]["err"].append(err)
            conv_data[m]["time"].append(d["elapsed_ms"])
            print(f"  {err:>12.4e}", end="")
        print()

    # ------ 1c: Длительное интегрирование ------
    print()
    print("  1c. Длительное интегрирование (t=100, h=0.01) — накопление ошибки")
    print()
    t_long = 100.0
    h_long = 0.01

    print(f"  {'Метод':<24} {'Max|Δx|':>12} {'ΔE/E₀':>12} {'Время,мс':>10}")
    divider()

    for m in METHODS:
        d = solve("harmonic", m, {"omega": omega}, y0, t_long, h_long)
        max_dx = max(abs(d["y"][i][0] - math.cos(omega*d["t"][i]))
                     for i in range(len(d["t"])))
        E = [(yi[1]**2 + omega**2 * yi[0]**2)/2 for yi in d["y"]]
        E0 = E[0]
        dE = max(abs(e - E0) for e in E) / abs(E0) if abs(E0) > 1e-15 else 0
        print(f"  {METHOD_NAMES[m]:<24} {max_dx:>12.4e} {dE:>12.4e} "
              f"{d['elapsed_ms']:>10.1f}")

    # Графики
    if HAS_MPL:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

        # 1) Решение x(t) — все методы при h=0.01
        ax = axes[0]
        t_exact = [i*0.01 for i in range(int(20/0.01)+1)]
        x_exact = [math.cos(omega*t) for t in t_exact]
        ax.plot(t_exact, x_exact, 'k-', linewidth=2, alpha=0.3, label="Точное")
        for m in ["rk4", "pece", "trapezoid"]:
            d = res_data[m]
            ax.plot(d["t"], [y[0] for y in d["y"]], linewidth=1,
                    color=COLORS[m], label=METHOD_NAMES[m])
        ax.set_xlabel("t"); ax.set_ylabel("x(t)")
        ax.set_title("Решение осциллятора (h=0.01)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 20)

        # 2) Сходимость — log-log
        ax = axes[1]
        for m in METHODS:
            cd = conv_data[m]
            if cd["err"] and all(e > 0 for e in cd["err"]):
                ax.loglog(cd["h"], cd["err"], marker=MARKERS[m],
                          color=COLORS[m], linewidth=2, markersize=6,
                          label=METHOD_NAMES[m])
        ax.set_xlabel("Шаг h"); ax.set_ylabel("Max |x_числ - x_точн|")
        ax.set_title("Сходимость к точному решению")
        ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)

        # 3) Отклонение x(t) от точного при h=0.01, t∈[0,20]
        ax = axes[2]
        for m in METHODS:
            d = res_data[m]
            dx = [abs(d["y"][i][0] - math.cos(omega*d["t"][i]))
                  for i in range(len(d["t"]))]
            ax.semilogy(d["t"], [max(e, 1e-16) for e in dx], linewidth=1,
                        color=COLORS[m], label=METHOD_NAMES[m])
        ax.set_xlabel("t"); ax.set_ylabel("|x(t) - cos(2t)|")
        ax.set_title("Рост погрешности координаты (h=0.01)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = FIG_DIR / "research_harmonic.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  График сохранён: {path}")


# ====================================================================
#  ИССЛЕДОВАНИЕ 2: Круговая орбита двух тел — все методы
# ====================================================================
def research_circular_orbit():
    header("ИССЛЕДОВАНИЕ 2: Круговая орбита двух тел (точное решение)")
    print()
    print("  G=1, m₁=m₂=1, расстояние=1, v=1/√2 ≈ 0.7071")
    print("  Точная орбита: окружность R=0.5, период T=π√2 ≈ 4.4429")
    print("  Источник: Гейдельбергский университет, практикум по выч. физике")
    print()

    G, m1, m2, r0 = 1.0, 1.0, 1.0, 0.5
    v_circ = 1.0 / math.sqrt(2)
    T = math.pi * math.sqrt(2)
    y0 = [-r0, 0.0, 0.0, -v_circ, r0, 0.0, 0.0, v_circ]

    # ------ 2a: Все методы, 5 периодов ------
    n_periods = 5
    t_end = n_periods * T
    h = 0.001

    print(f"  2a. Все методы, h={h}, t={n_periods}T ≈ {t_end:.2f}")
    print()
    print(f"  {'Метод':<24} {'|r₁-0.5| (5T)':>14} {'ΔE/E₀':>12} "
          f"{'ΔL/L₀':>12} {'Время,мс':>10}")
    divider()

    results = {}
    for m in METHODS:
        d = solve("nbody", m, {"N": 2, "G": G, "eps": 0.0, "masses": [m1, m2]},
                  y0, t_end, h)
        results[m] = d

        y_f = d["y"][-1]
        r1 = math.sqrt(y_f[0]**2 + y_f[1]**2)
        E0 = compute_E2(d["y"][0], m1, m2, G)
        Ef = compute_E2(y_f, m1, m2, G)
        L0 = compute_L2(d["y"][0], m1, m2)
        Lf = compute_L2(y_f, m1, m2)
        dE = abs(Ef-E0)/abs(E0) if abs(E0)>1e-15 else 0
        dL = abs(Lf-L0)/abs(L0) if abs(L0)>1e-15 else 0

        print(f"  {METHOD_NAMES[m]:<24} {abs(r1-r0):>14.4e} {dE:>12.4e} "
              f"{dL:>12.4e} {d['elapsed_ms']:>10.1f}")

    # ------ 2b: Точное vs численное в конкретных точках ------
    print()
    print("  2b. Координаты тела 1 в моменты t=T, 2T, ..., 5T")
    print(f"       Точные: x₁ = -0.5, y₁ = 0 (тело возвращается)")
    print()
    print(f"  {'Метод':<24}", end="")
    for k in range(1, n_periods+1):
        print(f"  {'|Δr| '+str(k)+'T':>12}", end="")
    print()
    divider()

    for m in METHODS:
        d = results[m]
        print(f"  {METHOD_NAMES[m]:<24}", end="")
        for k in range(1, n_periods+1):
            t_target = k * T
            idx = min(range(len(d["t"])), key=lambda i: abs(d["t"][i] - t_target))
            yi = d["y"][idx]
            # Точное: тело 1 возвращается в (-0.5, 0) каждый период
            dx = yi[0] - (-r0)
            dy = yi[1] - 0.0
            dr = math.sqrt(dx**2 + dy**2)
            print(f"  {dr:>12.4e}", end="")
        print()

    # Графики
    if HAS_MPL:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

        ax = axes[0]
        theta = [2*math.pi*i/300 for i in range(301)]
        ax.plot([r0*math.cos(t) for t in theta],
                [r0*math.sin(t) for t in theta],
                'k--', linewidth=2, alpha=0.3, label="Точная (R=0.5)")
        for m in ["rk4", "pece", "trapezoid"]:
            d = results[m]
            ax.plot([y[0] for y in d["y"]], [y[1] for y in d["y"]],
                    linewidth=0.5, color=COLORS[m], label=METHOD_NAMES[m])
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title("Орбита тела 1 (5 периодов)")
        ax.set_aspect("equal"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = axes[1]
        for m in METHODS:
            d = results[m]
            dr = [abs(math.sqrt(y[0]**2+y[1]**2) - r0) for y in d["y"]]
            ax.semilogy(d["t"], [max(e, 1e-16) for e in dr],
                        linewidth=1, color=COLORS[m], label=METHOD_NAMES[m])
        ax.set_xlabel("t"); ax.set_ylabel("|r₁ - 0.5|")
        ax.set_title("Отклонение от точной круговой орбиты")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = axes[2]
        for m in METHODS:
            d = results[m]
            E0 = compute_E2(d["y"][0], m1, m2, G)
            dE_arr = [abs(compute_E2(y, m1, m2, G) - E0) for y in d["y"]]
            ax.semilogy(d["t"], [max(e, 1e-16) for e in dE_arr],
                        linewidth=1, color=COLORS[m], label=METHOD_NAMES[m])
        ax.set_xlabel("t"); ax.set_ylabel("|E(t) - E₀|")
        ax.set_title("Абсолютный дрейф энергии")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = FIG_DIR / "research_circular_orbit.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  График сохранён: {path}")


# ====================================================================
#  ИССЛЕДОВАНИЕ 3: Три тела Лагранжа — все методы
# ====================================================================
def research_lagrange():
    header("ИССЛЕДОВАНИЕ 3: Три тела — решение Лагранжа (все методы)")
    print()
    print("  Точное решение (Лагранж, 1772): три тела m=1 в вершинах")
    print("  равностороннего △ со стороной a=1 вращаются с ω=√3.")
    print("  Расстояния между телами постоянны и равны a=1.")
    print()

    G, m, a = 1.0, 1.0, 1.0
    R = a / math.sqrt(3)
    omega = math.sqrt(G * 3*m / a**3)
    T = 2*math.pi / omega
    angles = [math.pi/2, math.pi/2 + 2*math.pi/3, math.pi/2 + 4*math.pi/3]

    y0 = []
    for th in angles:
        y0 += [R*math.cos(th), R*math.sin(th),
               -R*omega*math.sin(th), R*omega*math.cos(th)]

    t_end = 5 * T
    h = 0.0005

    print(f"  Период T = {T:.4f}, интегрируем 5T = {t_end:.2f}, h = {h}")
    print()

    def dist_bodies(yv, i, j):
        dx = yv[4*j] - yv[4*i]
        dy = yv[4*j+1] - yv[4*i+1]
        return math.sqrt(dx**2 + dy**2)

    print(f"  {'Метод':<24} {'|d₁₂-1| (5T)':>14} {'|d₁₃-1| (5T)':>14} "
          f"{'ΔE/E₀':>12} {'Время,мс':>10}")
    divider()

    results = {}
    for meth in METHODS:
        d = solve("nbody", meth, {"N": 3, "G": G, "eps": 0.0, "masses": [m,m,m]},
                  y0, t_end, h)
        results[meth] = d
        yf = d["y"][-1]
        d12 = dist_bodies(yf, 0, 1)
        d13 = dist_bodies(yf, 0, 2)

        def energy_3(yv):
            KE = sum(0.5*m*(yv[4*i+2]**2+yv[4*i+3]**2) for i in range(3))
            PE = sum(-G*m*m/dist_bodies(yv,i,j) for i in range(3) for j in range(i+1,3))
            return KE+PE
        E0 = energy_3(d["y"][0])
        Ef = energy_3(yf)
        dE = abs(Ef-E0)/abs(E0) if abs(E0)>1e-15 else 0

        print(f"  {METHOD_NAMES[meth]:<24} {abs(d12-a):>14.4e} {abs(d13-a):>14.4e} "
              f"{dE:>12.4e} {d['elapsed_ms']:>10.1f}")

    # Точные координаты тела 0 в момент t=T
    print()
    print("  Точные координаты тела 0 при t = kT (возвращается в начальную точку):")
    x0_exact = R * math.cos(angles[0])
    y0_exact = R * math.sin(angles[0])
    print(f"    x₀_exact = {x0_exact:.6f}, y₀_exact = {y0_exact:.6f}")
    print()
    print(f"  {'Метод':<24}", end="")
    for k in range(1, 6):
        print(f"  {'|Δr₀| '+str(k)+'T':>12}", end="")
    print()
    divider()
    for meth in METHODS:
        d = results[meth]
        print(f"  {METHOD_NAMES[meth]:<24}", end="")
        for k in range(1, 6):
            idx = min(range(len(d["t"])), key=lambda i: abs(d["t"][i] - k*T))
            yi = d["y"][idx]
            dr = math.sqrt((yi[0]-x0_exact)**2 + (yi[1]-y0_exact)**2)
            print(f"  {dr:>12.4e}", end="")
        print()

    if HAS_MPL:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        ax = axes[0]
        d = results["rk4"]
        cols = ['#2980b9', '#c0392b', '#27ae60']
        for b in range(3):
            ax.plot([y[4*b] for y in d["y"]], [y[4*b+1] for y in d["y"]],
                    color=cols[b], linewidth=0.5, label=f"Тело {b+1}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title("Орбиты трёх тел (решение Лагранжа, RK4)")
        ax.set_aspect("equal"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        ax = axes[1]
        for meth in METHODS:
            d = results[meth]
            dd = [abs(dist_bodies(d["y"][i], 0, 1) - a) for i in range(len(d["t"]))]
            ax.semilogy(d["t"], [max(e, 1e-16) for e in dd],
                        linewidth=1, color=COLORS[meth], label=METHOD_NAMES[meth])
        ax.set_xlabel("t"); ax.set_ylabel("|d₁₂ - 1|")
        ax.set_title("Отклонение расстояния от точного (все методы)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = FIG_DIR / "research_lagrange.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  График сохранён: {path}")


# ====================================================================
#  ИССЛЕДОВАНИЕ 4: Сводное сравнение методов
# ====================================================================
def research_summary():
    header("ИССЛЕДОВАНИЕ 4: Сводное сравнение эффективности методов")
    print()
    print("  Какой метод лучше для каждой задачи?")
    print()

    # Осциллятор
    omega = 2.0
    d_osc = {}
    for m in METHODS:
        d = solve("harmonic", m, {"omega": omega}, [1.0, 0.0], 20.0, 0.01)
        err = max(abs(d["y"][i][0] - math.cos(omega*d["t"][i]))
                  for i in range(len(d["t"])))
        d_osc[m] = (err, d["elapsed_ms"])

    # N тел (N=50, 1 период круговой)
    G, m1, m2, r0 = 1.0, 1.0, 1.0, 0.5
    v_circ = 1.0 / math.sqrt(2)
    T = math.pi * math.sqrt(2)
    y0_2b = [-r0, 0.0, 0.0, -v_circ, r0, 0.0, 0.0, v_circ]
    d_2b = {}
    for m in METHODS:
        d = solve("nbody", m, {"N": 2, "G": G, "eps": 0.0, "masses": [1.0, 1.0]},
                  y0_2b, T, 0.001)
        yf = d["y"][-1]
        dr = abs(math.sqrt(yf[0]**2+yf[1]**2) - r0)
        d_2b[m] = (dr, d["elapsed_ms"])

    print(f"  {'Метод':<24} {'Осц: |Δx|':>12} {'Осц: мс':>8} "
          f"{'2тела: |Δr|':>14} {'2тела: мс':>10}")
    divider()
    for m in METHODS:
        e_o, t_o = d_osc[m]
        e_n, t_n = d_2b[m]
        print(f"  {METHOD_NAMES[m]:<24} {e_o:>12.4e} {t_o:>8.2f} "
              f"{e_n:>14.4e} {t_n:>10.1f}")

    # Ранжирование
    print()
    print("  Ранжирование по точности на осцилляторе:")
    ranked = sorted(d_osc.items(), key=lambda x: x[1][0])
    for i, (m, (e, t)) in enumerate(ranked, 1):
        print(f"    {i}. {METHOD_NAMES[m]:<24} — {e:.4e}")

    print()
    print("  Ранжирование по точности на задаче двух тел:")
    ranked = sorted(d_2b.items(), key=lambda x: x[1][0])
    for i, (m, (e, t)) in enumerate(ranked, 1):
        print(f"    {i}. {METHOD_NAMES[m]:<24} — {e:.4e}")

    print()
    print("  Вывод:")
    print("    • Для осциллятора (гладкая задача): RK4 — наибольшая точность.")
    print("    • Для задачи N тел: RK4 и трапеции демонстрируют сопоставимую")
    print("      точность на круговых орбитах; Адамс-Башфорт 4 — наименьшее")
    print("      время вычислений при одном вызове правой части на шаг.")
    print("    • Метод трапеций проигрывает по точности на осцилляторе")
    print("      (порядок 2 vs 4), но хорошо сохраняет квадратичные инварианты.")


# ====================================================================
#  Вспомогательные функции
# ====================================================================
def compute_E2(yv, m1, m2, G):
    KE = 0.5*m1*(yv[2]**2+yv[3]**2) + 0.5*m2*(yv[6]**2+yv[7]**2)
    r = math.sqrt((yv[4]-yv[0])**2 + (yv[5]-yv[1])**2)
    PE = -G*m1*m2/r if r > 1e-15 else 0
    return KE + PE

def compute_L2(yv, m1, m2):
    return m1*(yv[0]*yv[3]-yv[1]*yv[2]) + m2*(yv[4]*yv[7]-yv[5]*yv[6])


# ====================================================================
if __name__ == "__main__":
    if not SOLVER.exists():
        print(f"Решатель не найден: {SOLVER}")
        print("Скомпилируйте: g++ -O2 -std=c++17 -o solver.exe solver.cpp")
        sys.exit(1)

    research_harmonic()
    research_circular_orbit()
    research_lagrange()
    research_summary()

    print("\n" + "=" * 90)
    print("  Все исследования завершены.")
    print(f"  Графики: {FIG_DIR}/")
    print("=" * 90)
