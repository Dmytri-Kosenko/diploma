/*
 * rk4_solver.cpp
 *
 * Решатель систем ОДУ методом Рунге-Кутты 4-го порядка.
 * Вход: JSON (stdin). Выход: JSON (stdout).
 *
 * Задачи:
 *   1. "harmonic" — гармонический осциллятор (2 ур-я, доли мс)
 *   2. "nbody"    — гравитационная задача N тел 2D (4N ур-й, 10-30 с)
 *
 * Компиляция: g++ -O2 -std=c++17 -o rk4_solver rk4_solver.cpp
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <functional>
#include <chrono>
#include <algorithm>

using Vec = std::vector<double>;
using RHS = std::function<Vec(double, const Vec&)>;

// ======== Минимальный JSON-парсер ========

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

// ======== RK4 ========

Vec operator+(const Vec& a, const Vec& b) { Vec r(a.size()); for(size_t i=0;i<a.size();i++) r[i]=a[i]+b[i]; return r; }
Vec operator*(double s, const Vec& v) { Vec r(v.size()); for(size_t i=0;i<v.size();i++) r[i]=s*v[i]; return r; }

struct Result { std::vector<double> t; std::vector<Vec> y; double ms; };

Result rk4(RHS f, Vec y0, double t0, double tf, double h) {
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

// ======== Задача 1: Гармонический осциллятор ========
// x'' + omega^2 * x = 0  =>  [x, v], [v, -omega^2 * x]

RHS make_harmonic(double omega) {
    return [omega](double, const Vec& y) -> Vec {
        return { y[1], -omega * omega * y[0] };
    };
}

// ======== Задача 2: Гравитационная задача N тел (2D) ========
//
// Состояние: [x0, y0, vx0, vy0, x1, y1, vx1, vy1, ...]
// Размерность: 4N.  Сложность правой части: O(N^2).
//
// dx_i/dt = vx_i
// dy_i/dt = vy_i
// dvx_i/dt = G * sum_{j!=i} m_j*(x_j - x_i) / (r_ij^2 + eps^2)^{3/2}
// dvy_i/dt = G * sum_{j!=i} m_j*(y_j - y_i) / (r_ij^2 + eps^2)^{3/2}

RHS make_nbody(int N, const std::vector<double>& masses, double G, double eps) {
    return [N, masses, G, eps](double, const Vec& y) -> Vec {
        Vec d(4*N, 0.0);
        double eps2 = eps * eps;
        for (int i = 0; i < N; i++) {
            double xi = y[4*i], yi = y[4*i+1];
            d[4*i]   = y[4*i+2];   // dx/dt = vx
            d[4*i+1] = y[4*i+3];   // dy/dt = vy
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

// ======== Вывод JSON ========

void out_json(const Result& r, const std::string& sys, int dim, int skip=1) {
    std::cout << "{\"system\":\"" << sys << "\",\"dimension\":" << dim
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
    std::string input((std::istreambuf_iterator<char>(std::cin)),
                       std::istreambuf_iterator<char>());
    JP parser(input); JVal root = parser.parse();

    std::string sys = root["system"].str();
    double t0 = root["t_start"].num(), tf = root["t_end"].num(), h = root["h"].num();

    Vec y0;
    for (size_t i = 0; i < root["y0"].size(); i++) y0.push_back(root["y0"][i].num());

    const auto& par = root["params"];
    RHS f; int dim; int skip = 1;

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
    } else {
        std::cerr << "Unknown system: " << sys << std::endl; return 1;
    }

    Result res = rk4(f, y0, t0, tf, h);
    out_json(res, sys, dim, skip);
    return 0;
}
