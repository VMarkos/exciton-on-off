from sympy import Symbol, simplify, cos, sin, cot, tan, lambdify, nsolve
from scipy.optimize import root_scalar
import numpy as np
from typing import Iterable
from matplotlib import pyplot as plt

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
    omega_val = np.sqrt(v ** 2 + 1 / hbar_val ** 2) 
    m_z_val = 1 / (hbar_val * omega_val)
    t1_val = (thetai - thetaf) / (2 * v)
    # Solution
    # ft2 = cot(t2 / (2 * hbar)) - m_z * tan(omega * t1 / 2)
    ft2 = sin(omega * t1) * cos(t2 / (2 * hbar)) - m_z * (1 - cos(omega * t1)) * sin(t2 / (2 * hbar))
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

def compute_timings_in_range(vs: Iterable[float]) -> list[float]:
    t2_vals = []
    for v in vs:
        v = compute_timings(v)
        t2_vals.append(v)
    return t2_vals

def main():
    vs = np.arange(0.1, 1, 0.005)
    sols = compute_timings_in_range(vs)
    pos_sols = [ x / np.pi if x >=0 else None for x in sols ]
    plt.plot(vs, pos_sols, ".")
    plt.plot(vs, [1] * len(sols))
    plt.ylabel("T/$\pi$", fontsize=16)
    plt.xlabel("$v$", fontsize=16)
    plt.show()

if __name__ == "__main__":
    main()

