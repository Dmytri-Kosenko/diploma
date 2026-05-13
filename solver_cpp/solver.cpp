/*
 * solver.cpp
 *
 * Решатель систем ОДУ тремя методами:
 *   1. RK4 — явный метод Рунге-Кутты 4-го порядка
 *   2. trapezoid — неявный метод трапеций (Кранка-Николсон), 2-й порядок
 *   3. adams4 — явный метод Адамса-Башфорта 4-го порядка (многошаговый)
 *
 * Задачи: harmonic, nbody.
 * Вход: JSON (stdin). Выход: JSON (stdout).
 *
 * Компиляция: g++ -O2 -std=c++17 -o solver solver.cpp
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <functional>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <cctype>
#include <exception>

using Vec = std::vector<double>;
using RHS = std::function<Vec(double, const Vec&)>;

// ======== JSON-парсер ========

struct JVal {
    enum T { STR, NUM, ARR, OBJ, NONE } type = NONE;
    std::string s; double n = 0;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
    double num() const { return n; }
    const std::string& str() const { return s; }
    const JVal& operator[](const std::string& k) const {
        for (auto& p : o) if (p.first == k) return p.second;
        static JVal none; return none;
    }
    const JVal& operator[](size_t i) const { return a[i]; }
    size_t size() const { return a.size(); }
    bool has(const std::string& k) const {
        for (auto& p : o) if (p.first == k) return true; return false;
    }
};

class JP {
    const std::string& s; size_t p = 0;
    void ws() { while (p < s.size() && isspace(s[p])) p++; }
    std::string ps() {
        p++; std::string r;
        while (p < s.size() && s[p] != '"') { if (s[p]=='\\') p++; r += s[p]; p++; }
        p++; return r;
    }
    double pn() {
        size_t st = p; if (s[p]=='-') p++;
        while (p<s.size()&&(isdigit(s[p])||s[p]=='.'||s[p]=='e'||s[p]=='E'||s[p]=='+'||s[p]=='-')) p++;
        return std::stod(s.substr(st, p-st));
    }
public:
    JP(const std::string& in) : s(in) {}
    JVal parse() {
        ws(); JVal v; if (p >= s.size()) return v; char c = s[p];
        if (c == '"') { v.type = JVal::STR; v.s = ps(); }
        else if (c == '{') {
            v.type = JVal::OBJ; p++; ws();
            while (p<s.size()&&s[p]!='}') { ws(); auto k=ps(); ws(); p++; ws(); v.o.push_back({k,parse()}); ws(); if(p<s.size()&&s[p]==',')p++; }
            if(p<s.size())p++;
        } else if (c == '[') {
            v.type = JVal::ARR; p++; ws();
            while (p<s.size()&&s[p]!=']') { v.a.push_back(parse()); ws(); if(p<s.size()&&s[p]==',')p++; ws(); }
            if(p<s.size())p++;
        } else { v.type = JVal::NUM; v.n = pn(); }
        return v;
    }
};

// ======== Векторные операции ========
Vec operator+(const Vec& a, const Vec& b) { Vec r(a.size()); for(size_t i=0;i<a.size();i++) r[i]=a[i]+b[i]; return r; }
Vec operator-(const Vec& a, const Vec& b) { Vec r(a.size()); for(size_t i=0;i<a.size();i++) r[i]=a[i]-b[i]; return r; }
Vec operator*(double s, const Vec& v) { Vec r(v.size()); for(size_t i=0;i<v.size();i++) r[i]=s*v[i]; return r; }

double norm_inf(const Vec& v) {
    double m = 0; for (auto x : v) m = std::max(m, std::abs(x)); return m;
}

struct Result { std::vector<double> t; std::vector<Vec> y; double ms; };

// ============================================================================
// МЕТОД 1: RK4 (явный, 4-й порядок)
// ============================================================================

Result solve_rk4(RHS f, Vec y0, double t0, double tf, double h) {
    auto clk = std::chrono::high_resolution_clock::now();
    int steps = (int)std::ceil((tf - t0) / h);
    size_t dim = y0.size();
    Result res; res.t.reserve(steps+1); res.y.reserve(steps+1);
    double t = t0; Vec y = y0;
    res.t.push_back(t); res.y.push_back(y);
    for (int s = 0; s < steps; s++) {
        double ha = std::min(h, tf - t);
        Vec k1 = ha * f(t, y);
        Vec k2 = ha * f(t + ha/2, y + 0.5*k1);
        Vec k3 = ha * f(t + ha/2, y + 0.5*k2);
        Vec k4 = ha * f(t + ha, y + k3);
        for (size_t i = 0; i < dim; i++)
            y[i] += (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) / 6.0;
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
    }
    res.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - clk).count();
    return res;
}

// ============================================================================
// МЕТОД 2: Неявный метод трапеций (2-й порядок)
//
// y_{n+1} = y_n + (h/2) * [f(t_n, y_n) + f(t_{n+1}, y_{n+1})]
//
// Решается фиксированной итерацией:
//   y^{(0)} = y_n + h * f(t_n, y_n)              (предиктор — явный Эйлер)
//   y^{(k+1)} = y_n + (h/2) * [f_n + f(t_{n+1}, y^{(k)})]   (корректор)
// до сходимости с точностью TOL или max_iter раз.
// ============================================================================

Result solve_trapezoid(RHS f, Vec y0, double t0, double tf, double h) {
    auto clk = std::chrono::high_resolution_clock::now();
    int steps = (int)std::ceil((tf - t0) / h);
    size_t dim = y0.size();
    Result res; res.t.reserve(steps+1); res.y.reserve(steps+1);
    double t = t0; Vec y = y0;
    res.t.push_back(t); res.y.push_back(y);

    const double TOL = 1e-10;
    const int MAX_ITER = 50;

    for (int s = 0; s < steps; s++) {
        double ha = std::min(h, tf - t);
        Vec fn = f(t, y);
        // Предиктор: явный Эйлер
        Vec y_next = y + ha * fn;
        // Корректор: фиксированная итерация
        for (int it = 0; it < MAX_ITER; it++) {
            Vec f_next = f(t + ha, y_next);
            Vec y_new(dim);
            for (size_t i = 0; i < dim; i++)
                y_new[i] = y[i] + (ha/2.0) * (fn[i] + f_next[i]);
            Vec diff = y_new - y_next;
            y_next = y_new;
            if (norm_inf(diff) < TOL) break;
        }
        y = y_next;
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
    }
    res.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - clk).count();
    return res;
}

// ============================================================================
// МЕТОД 3: Метод Адамса-Башфорта 4-го порядка (явный, многошаговый)
//
// y_{n+1} = y_n + (h/24) * (55 f_n - 59 f_{n-1} + 37 f_{n-2} - 9 f_{n-3})
//
// Требует значения f на 4 предыдущих шагах. Первые 3 шага вычисляются
// методом RK4 (разгон).
// ============================================================================

Result solve_adams4(RHS f, Vec y0, double t0, double tf, double h) {
    auto clk = std::chrono::high_resolution_clock::now();
    int steps = (int)std::ceil((tf - t0) / h);
    size_t dim = y0.size();
    Result res; res.t.reserve(steps+1); res.y.reserve(steps+1);
    double t = t0; Vec y = y0;
    res.t.push_back(t); res.y.push_back(y);

    // Хранилище значений f на 4 последних шагах
    std::vector<Vec> f_hist;
    f_hist.push_back(f(t, y));

    // Разгон: первые 3 шага методом RK4
    for (int s = 0; s < std::min(3, steps); s++) {
        double ha = std::min(h, tf - t);
        Vec k1 = ha * f(t, y);
        Vec k2 = ha * f(t + ha/2, y + 0.5*k1);
        Vec k3 = ha * f(t + ha/2, y + 0.5*k2);
        Vec k4 = ha * f(t + ha, y + k3);
        for (size_t i = 0; i < dim; i++)
            y[i] += (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) / 6.0;
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
        f_hist.push_back(f(t, y));
    }

    // Основной цикл: метод Адамса-Башфорта 4-го порядка
    for (int s = 3; s < steps; s++) {
        double ha = std::min(h, tf - t);
        const Vec& f_n  = f_hist[f_hist.size()-1];
        const Vec& f_n1 = f_hist[f_hist.size()-2];
        const Vec& f_n2 = f_hist[f_hist.size()-3];
        const Vec& f_n3 = f_hist[f_hist.size()-4];
        for (size_t i = 0; i < dim; i++)
            y[i] += (ha/24.0) * (55*f_n[i] - 59*f_n1[i] + 37*f_n2[i] - 9*f_n3[i]);
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
        f_hist.push_back(f(t, y));
        // Можно ограничить размер истории для экономии памяти
        if (f_hist.size() > 4) {
            f_hist.erase(f_hist.begin());
        }
    }

    res.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - clk).count();
    return res;
}

// ============================================================================
// МЕТОД 4: Адамс-Моултон 2-го порядка (AM2, неявная формула трапеций)
//
// y_{n+1} = y_n + (h/2) * [ f(t_n, y_n) + f(t_{n+1}, y_{n+1}) ]
//
// В терминах семейства Адамса-Моултона это одношаговая формула второго
// порядка. Значение y_{n+1} находится фиксированной итерацией. В проекте
// отдельно оставлен метод trapezoid с той же математической схемой, чтобы
// можно было сравнивать реализацию метода трапеций и реализацию AM2.
// ============================================================================

Result solve_am2(RHS f, Vec y0, double t0, double tf, double h) {
    auto clk = std::chrono::high_resolution_clock::now();
    int steps = (int)std::ceil((tf - t0) / h);
    size_t dim = y0.size();
    Result res; res.t.reserve(steps+1); res.y.reserve(steps+1);
    double t = t0; Vec y = y0;
    res.t.push_back(t); res.y.push_back(y);

    const double TOL = 1e-12;
    const int MAX_ITER = 80;

    for (int s = 0; s < steps; s++) {
        double ha = std::min(h, tf - t);
        Vec fn = f(t, y);

        // Начальное приближение: явный Эйлер.
        Vec y_next = y + ha * fn;

        // Неявный корректор Адамса-Моултона 2-го порядка.
        for (int it = 0; it < MAX_ITER; it++) {
            Vec f_next = f(t + ha, y_next);
            Vec y_new(dim);
            for (size_t i = 0; i < dim; i++)
                y_new[i] = y[i] + (ha/2.0) * (fn[i] + f_next[i]);
            Vec diff = y_new - y_next;
            y_next = y_new;
            if (norm_inf(diff) < TOL) break;
        }

        y = y_next;
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
    }

    res.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - clk).count();
    return res;
}

// ============================================================================
// МЕТОД 5: Прогноз-коррекция (Адамс-Башфорт 4 + Адамс-Мултон 4)
//
// Предиктор (AB4):
//   y*_{n+1} = y_n + (h/24)(55 f_n - 59 f_{n-1} + 37 f_{n-2} - 9 f_{n-3})
//
// Корректор (AM4, неявный):
//   y_{n+1} = y_n + (h/24)(9 f(t_{n+1}, y_{n+1}) + 19 f_n - 5 f_{n-1} + f_{n-2})
//   начальное приближение берется из AB4, затем выполняются фиксированные итерации.
//
// Порядок точности: 4. Разгон — 3 шага RK4.
// ============================================================================

Result solve_pece(RHS f, Vec y0, double t0, double tf, double h) {
    auto clk = std::chrono::high_resolution_clock::now();
    int steps = (int)std::ceil((tf - t0) / h);
    size_t dim = y0.size();
    Result res; res.t.reserve(steps+1); res.y.reserve(steps+1);
    double t = t0; Vec y = y0;
    res.t.push_back(t); res.y.push_back(y);

    std::vector<Vec> f_hist;
    f_hist.push_back(f(t, y));

    // Разгон: первые 3 шага методом RK4
    for (int s = 0; s < std::min(3, steps); s++) {
        double ha = std::min(h, tf - t);
        Vec k1 = ha * f(t, y);
        Vec k2 = ha * f(t + ha/2, y + 0.5*k1);
        Vec k3 = ha * f(t + ha/2, y + 0.5*k2);
        Vec k4 = ha * f(t + ha, y + k3);
        for (size_t i = 0; i < dim; i++)
            y[i] += (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) / 6.0;
        t += ha;
        res.t.push_back(t); res.y.push_back(y);
        f_hist.push_back(f(t, y));
    }

    // Основной цикл: PECE (Predict-Evaluate-Correct-Evaluate)
    for (int s = 3; s < steps; s++) {
        double ha = std::min(h, tf - t);
        const Vec& fn  = f_hist[f_hist.size()-1];
        const Vec& fn1 = f_hist[f_hist.size()-2];
        const Vec& fn2 = f_hist[f_hist.size()-3];
        const Vec& fn3 = f_hist[f_hist.size()-4];

        // Predict (AB4)
        Vec y_pred(dim);
        for (size_t i = 0; i < dim; i++)
            y_pred[i] = y[i] + (ha/24.0)*(55*fn[i] - 59*fn1[i] + 37*fn2[i] - 9*fn3[i]);

        // Evaluate + Correct (AM4). Делаем несколько фиксированных итераций,
        // чтобы корректно учитывать зависимость правой части от y_{n+1}.
        Vec y_corr = y_pred;
        for (int it = 0; it < 4; it++) {
            Vec f_pred = f(t + ha, y_corr);
            Vec y_new(dim);
            for (size_t i = 0; i < dim; i++)
                y_new[i] = y[i] + (ha/24.0)*(9*f_pred[i] + 19*fn[i] - 5*fn1[i] + fn2[i]);
            Vec diff = y_new - y_corr;
            y_corr = y_new;
            if (norm_inf(diff) < 1e-12) break;
        }
        y = y_corr;

        t += ha;
        res.t.push_back(t); res.y.push_back(y);

        // Evaluate (для следующего шага)
        f_hist.push_back(f(t, y));
        if (f_hist.size() > 4) f_hist.erase(f_hist.begin());
    }

    res.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - clk).count();
    return res;
}

// ============================================================================
// Задача 1: Гармонический осциллятор
// ============================================================================

RHS make_harmonic(double omega) {
    return [omega](double, const Vec& y) -> Vec {
        return { y[1], -omega * omega * y[0] };
    };
}

// ============================================================================
// Задача 2: Гравитационная задача N тел (2D)
// ============================================================================

RHS make_nbody(int N, const std::vector<double>& masses, double G, double eps) {
    return [N, masses, G, eps](double, const Vec& y) -> Vec {
        Vec d(4*N, 0.0);
        double eps2 = eps * eps;
        for (int i = 0; i < N; i++) {
            double xi = y[4*i], yi = y[4*i+1];
            d[4*i]   = y[4*i+2];
            d[4*i+1] = y[4*i+3];
            double ax = 0, ay = 0;
            for (int j = 0; j < N; j++) {
                if (i == j) continue;
                double dx = y[4*j] - xi, dy = y[4*j+1] - yi;
                double r2 = dx*dx + dy*dy + eps2;
                double inv3 = 1.0 / (r2 * std::sqrt(r2));
                ax += G * masses[j] * dx * inv3;
                ay += G * masses[j] * dy * inv3;
            }
            d[4*i+2] = ax;
            d[4*i+3] = ay;
        }
        return d;
    };
}

// ============================================================================
// Задача 3: Полиномиальные задачи для тестирования
//
// Базовый вариант:
//   y' = n*t^{n-1}, y(0)=0  =>  y = t^n
//
// Вариант forced=1 используется в тестах ВКР:
//   y' = n*t^{n-1} + y - t^n, y(0)=0  =>  y = t^n
//
// Такая форма совпадает с заданиями вида:
//   y' = 4x^3 + y - x^4,  y(0)=0,  y_exact=x^4.
// ============================================================================

RHS make_poly(int degree, bool forced=false) {
    return [degree, forced](double t, const Vec& y) -> Vec {
        double val = degree * std::pow(t, degree - 1);
        if (forced) {
            val += y[0] - std::pow(t, degree);
        }
        return { val };
    };
}

// ======== Вывод JSON ========

void out_json(const Result& r, const std::string& sys, const std::string& method, int dim, int skip=1) {
    std::cout << std::setprecision(17);
    std::cout << "{\"system\":\"" << sys << "\",\"method\":\"" << method
              << "\",\"dimension\":" << dim
              << ",\"n_steps\":" << r.t.size()-1
              << ",\"elapsed_ms\":" << r.ms << ",\"t\":[";
    bool f = true;
    for (size_t i=0; i<r.t.size(); i+=skip) { if(!f) std::cout<<","; std::cout<<r.t[i]; f=false; }
    std::cout << "],\"y\":["; f = true;
    for (size_t i=0; i<r.y.size(); i+=skip) {
        if(!f) std::cout<<","; std::cout<<"[";
        for (size_t j=0; j<r.y[i].size(); j++) { if(j) std::cout<<","; std::cout<<r.y[i][j]; }
        std::cout<<"]"; f=false;
    }
    std::cout << "]}" << std::endl;
}

// ======== MAIN ========

int main() {
    try {
        std::string input((std::istreambuf_iterator<char>(std::cin)),
                           std::istreambuf_iterator<char>());
        JP parser(input); JVal root = parser.parse();

        std::string sys = root["system"].str();
        std::string method = root.has("method") ? root["method"].str() : "rk4";
        double t0 = root["t_start"].num(), tf = root["t_end"].num(), h = root["h"].num();

        Vec y0;
        for (size_t i = 0; i < root["y0"].size(); i++) y0.push_back(root["y0"][i].num());

        const auto& par = root["params"];
        RHS f; int dim = 0; int skip = 1;

        if (sys == "harmonic") {
            f = make_harmonic(par.has("omega") ? par["omega"].num() : 1.0);
            dim = 2;
        } else if (sys == "nbody") {
            int N = (int)par["N"].num();
            double G = par.has("G") ? par["G"].num() : 1.0;
            double eps = par.has("eps") ? par["eps"].num() : 0.01;
            dim = 4 * N;
            std::vector<double> masses(N, 1.0);
            if (par.has("masses"))
                for (int i = 0; i < N && i < (int)par["masses"].size(); i++)
                    masses[i] = par["masses"][i].num();
            f = make_nbody(N, masses, G, eps);
            skip = std::max(1, (int)((tf-t0)/h) / 500);
        } else if (sys == "poly") {
            int degree = par.has("degree") ? (int)par["degree"].num() : 2;
            bool forced = par.has("forced") ? (std::abs(par["forced"].num()) > 0.5) : false;
            f = make_poly(degree, forced);
            dim = 1;
        } else {
            std::cerr << "Unknown system: " << sys << std::endl; return 1;
        }

        Result res;
        if (method == "rk4")             res = solve_rk4(f, y0, t0, tf, h);
        else if (method == "trapezoid")  res = solve_trapezoid(f, y0, t0, tf, h);
        else if (method == "adams4")     res = solve_adams4(f, y0, t0, tf, h);
        else if (method == "am2")        res = solve_am2(f, y0, t0, tf, h);
        else if (method == "pece")       res = solve_pece(f, y0, t0, tf, h);
        else { std::cerr << "Unknown method: " << method << std::endl; return 1; }

        out_json(res, sys, method, dim, skip);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 2;
    } catch (...) {
        std::cerr << "Fatal unknown error" << std::endl;
        return 3;
    }
}
