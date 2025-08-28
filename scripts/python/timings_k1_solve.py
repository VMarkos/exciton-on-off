import sympy as sp
from scipy.optimize import root_scalar, fsolve
import numpy as np
from typing import Iterable, Callable
from matplotlib import pyplot as plt
import itertools as it
from mpl_toolkits.mplot3d import Axes3D
import json
import os

plt.rcParams["text.usetex"] = True


def compute_timings(v: float) -> float:
    # Symbol definitions
    t1 = Symbol("t1")
    t2 = Symbol("t2")
    t3 = Symbol("t3")
    omega = Symbol("omega")
    m_y = Symbol("m_y")
    m_z = Symbol("m_z")
    hbar = Symbol("hbar")
    # Symbol values
    thetai = np.pi - np.arctan(0.1)
    thetaf = np.arctan(0.1)
    hbar_val = 1
    omega_val = np.sqrt(v**2 + 1 / hbar_val**2)
    m_z_val = 1 / (hbar_val * omega_val)
    t1_val = (thetai - thetaf) / (2 * v)
    # Solution
    # ft2 = cot(t2 / (2 * hbar)) - m_z * tan(omega * t1 / 2)
    ft2 = sin(omega * t1) * cos(t2 / (2 * hbar)) - m_z * (1 - cos(omega * t1)) * sin(
        t2 / (2 * hbar)
    )
    values = {
        hbar: hbar_val,
        omega: omega_val,
        m_z: m_z_val,
        t1: t1_val,
    }
    ft2 = ft2.subs(values)
    lam_ft2 = lambdify(t2, ft2)
    sol = root_scalar(lam_ft2, x0=0.01)
    total_durations = sol.root + t1_val
    return total_durations


def compute_timings_in_range(
    k: int, vmin: float, vmax: float, vstep: float = 0.05
) -> dict[float, tuple[float, float, float]]:
    vs = np.arange(vmin, vmax, vstep)
    timings = {float(v): compute_arb_timings(k, v) for v in vs}
    return timings


def compute_arb_timings(k: int, v: float) -> tuple[float, float, float]:
    t1 = sp.Symbol("t1")
    t2 = sp.Symbol("t2")
    t3 = sp.Symbol("t3")
    t = sp.Symbol("t")
    hbar = sp.Symbol("hbar")
    omega = sp.Symbol("omega")
    m_y = sp.Symbol("m_y")
    m_z = sp.Symbol("m_z")
    f1 = sp.cos(omega * t)
    f2 = -sp.I * m_y * sp.sin(omega * t)
    f3 = -sp.I * m_z * sp.sin(omega * t)
    f4 = 1 - m_y**2 * (1 - sp.cos(omega * t))
    f5 = -m_y * m_z * (1 - sp.cos(omega * t))
    f6 = 1 - m_z**2 * (1 - sp.cos(omega * t))
    c = (
        (f1, 0, f2, f3),
        (0, 1, 0, 0),
        (f2, 0, f4, f5),
        (f3, 0, f5, f6),
    )
    c1 = [[e.subs({t: t1}) if not isinstance(e, int) else e for e in row] for row in c]
    c2 = [
        [e.subs({t: t2, m_y: 0, m_z: 1}) if not isinstance(e, int) else e for e in row]
        for row in c
    ]
    c3 = [[e.subs({t: t3}) if not isinstance(e, int) else e for e in row] for row in c]
    cs = (c1, c2, c3)
    A = [0, 1, 2, 3]
    ay = 0
    theta_i = np.pi - np.atan(0.1)
    theta_f = np.atan(0.1)
    hbar_val = 1
    t1_val = 0.5 * ((theta_i - theta_f) / v - (k - 1) * t3)
    omega_val = np.sqrt(v**2 + 1 / hbar_val**2)
    a_coeff = m_z * (1 - sp.cos(omega * t3))  # A / m_z
    b_coeff = m_y**2 * (
        (1 - sp.cos(omega * t3)) * sp.sin(omega * t1)
        - sp.sin(omega * t3) * (1 - sp.cos(omega * t1))
    ) + sp.sin(
        omega * t3
    )  # B / m_z
    t2_val = 2 * hbar * sp.acot(-b_coeff / a_coeff)
    can_2_sum = lambda beta: sum(
        [compute_can(a, (k - 2) // 2, *cs) * c2[beta][a] for a in A]
    )
    if k & 1 == 0:
        ay = sp.simplify(
            sp.cos(omega * t3 / 2) * can_2_sum(0)
            - sp.I * m_y * sp.sin(omega * t3 / 2) * can_2_sum(2)
            - sp.I * m_z * sp.sin(omega * t3 / 2) * can_2_sum(3)
        )
    else:
        ay = sp.simplify(
            compute_can(0, (k - 1) // 2, *cs) * sp.cos(t2 / (2 * hbar))
            - sp.I * compute_can(3, (k - 1) // 2, *cs) * sp.sin(t2 / (2 * hbar))
        )
    ay = ay.subs({t2: t2_val})
    values = {
        hbar: hbar_val,
        omega: omega_val,
        t1: t1_val,
        m_y: -v / omega_val,
        m_z: 1 / (hbar_val * omega_val),
    }
    f = sp.lambdify(t3, ay.subs(values) / sp.I)

    t3_sol = fsolve(f, 0.5)
    t1_sol = sp.N(t1_val.subs({t3: t3_sol[0]}))
    t2_sol = sp.N(t2_val.subs(values).subs({t1: t1_sol, t3: t3_sol[0]}))
    t2_sol = find_min_pos_root(t2_sol, step=2 * np.pi * hbar_val)
    timings = [float(t) for t in (t1_sol, t2_sol, t3_sol[0])]
    return timings


def find_min_pos_root(r: float, step: float) -> float:
    while r <= 0:
        r += step
    return r


def write_timings(timings, target_path: str) -> None:
    with open(target_path, "w") as file:
        json.dump(timings, file)


def plot_2d(*fs: list[Callable]) -> None:
    xs = np.linspace(0, 2)
    fig, ax = plt.subplots()
    for f in fs:
        ax.plot(xs, f(xs))
    plt.show()


def plot_3d(*fs: list[Callable]) -> None:
    t2 = np.arange(0.0, 5.0, 0.1)
    t3 = np.arange(0.0, 5.0, 0.1)

    T2, T3 = np.meshgrid(t2, t3)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for f in fs:
        ax.plot_surface(T2, T3, f(T2, T3))
    plt.xlabel("$\\tau_2$", fontsize=16)
    plt.ylabel("$\\tau_3$", fontsize=16)
    plt.show()


def compute_can(alpha: int, n: int, c1, c2, c3):
    """alpha: 0: I, 1: x, 2: y, 3: z, n = 0,1,2,..."""
    if n == 0:
        return c1[alpha][2]
    A = [0, 1, 2, 3]
    alpha_combinations = it.product(A, repeat=2 * n)
    can = sp.simplify(
        sum(
            map(lambda a: compute_can_term(a, n, alpha, c1, c2, c3), alpha_combinations)
        )
    )
    return can


def compute_can_term(alphas: Iterable[int], n: int, alpha: int, c1, c2, c3):
    # print(alphas)
    c01y = c1[alphas[0]][2]
    c120 = c2[alphas[1]][alphas[0]]
    ca32n_1 = c3[alpha][alphas[-1]]
    product_terms = []
    for j in range(1, n):
        c2j32j_1 = c3[alphas[2 * j]][alphas[2 * j - 1]]
        c2j_122j = c2[alphas[2 * j + 1]][alphas[2 * j]]
        product_terms.append(c2j32j_1 * c2j_122j)
    product_term = np.prod(product_terms)
    term = sp.simplify(c01y * c120 * product_term * ca32n_1)
    return term


def compute_timings_in_range_old(vs: Iterable[float]) -> list[float]:
    t2_vals = []
    for v in vs:
        v = compute_timings(v)
        t2_vals.append(v)
    return t2_vals


def main_old():
    vs = np.arange(0.1, 1, 0.005)
    sols = compute_timings_in_range(vs)
    pos_sols = [x / np.pi if x >= 0 else None for x in sols]
    plt.plot(vs, pos_sols, ".")
    plt.plot(vs, [1] * len(sols))
    plt.ylabel("T/$\pi$", fontsize=16)
    plt.xlabel("$v$", fontsize=16)
    plt.show()


def main():
    vmin = float(input("vmin: "))
    vmax = float(input("vmax: "))
    k = int(input("k: "))
    timings = compute_timings_in_range(k, vmin, vmax)
    CWD = os.path.abspath(os.path.dirname(__file__))
    RESULTS_PATH = os.path.join(CWD, "results")
    if not os.path.isdir(RESULTS_PATH):
        os.mkdir(RESULTS_PATH)
    PATH = os.path.join(RESULTS_PATH, f"timings_k{k}_vmin{vmin}_vmax{vmax}.json")
    write_timings(timings, PATH)


if __name__ == "__main__":
    main()
