# api/TimingsTestCase.py

import sympy as sp
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
import itertools as it
import json
import os
from typing import Iterable

class TimingsTestCase:
    """ Computes t1, t2, t3 and tk for given k and a range of values for v """
    def __init__(self, k: int, vmin: float=0.2, vmax: float=1.2, vstep: float=0.05) -> None:
        self._init_params()
        self.k = k
        self.vmin = vmin
        self.vmax = vmax
        self.vstep = vstep
        self.timings: dict[float, tuple[float, float, float, float]] = dict()
        self.target_path: str = ""

    # Symbols needed for the description of the system
    def _init_params(self) -> None:
        self.t1 = sp.Symbol('t1')
        self.t2 = sp.Symbol('t2')
        self.t3 = sp.Symbol('t3')
        self.t = sp.Symbol('t')
        self.hbar = sp.Symbol("hbar")
        self.omega = sp.Symbol("omega")
        self.m_y = sp.Symbol("m_y")
        self.m_z = sp.Symbol("m_z")
        self.f1 = sp.cos(self.omega * self.t)
        self.f2 = -sp.I * self.m_y * sp.sin(self.omega * self.t)
        self.f3 = -sp.I * self.m_z * sp.sin(self.omega * self.t)
        self.f4 = 1 - self.m_y ** 2 * (1 - sp.cos(self.omega * self.t))
        self.f5 = -self.m_y * self.m_z * (1 - sp.cos(self.omega * self.t))
        self.f6 = 1 - self.m_z ** 2 * (1 - sp.cos(self.omega * self.t))
        self.c = (
            (self.f1, 0, self.f2, self.f3),
            (0, 1, 0, 0),
            (self.f2, 0, self.f4, self.f5),
            (self.f3, 0, self.f5, self.f6),
        )
        self.c1 = [ [ e.subs({ self.t: self.t1 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.c2 = [ [ e.subs({ self.t: self.t2, self.m_y: 0, self.m_z: 1 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.c3 = [ [ e.subs({ self.t: self.t3 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.cs = (self.c1, self.c2, self.c3)
        self.A = [0, 1, 2, 3]

        # Constants
        self.theta_i = np.pi - np.atan(0.1)
        self.theta_f = np.atan(0.1)

        # Path related stuff
        self.CWD = os.path.abspath(os.path.dirname(__file__))

    def run(self) -> None:
        sr = self._trivial_run if self.k == 1 else self.single_run
        vs = np.arange(self.vmin, self.vmax, self.vstep)
        for v in vs:
            sr(v)

    def single_run(self, v: float) -> None:
        ay = 0
        can_2_sum = lambda beta: sum([ self._compute_can(a, (self.k - 2) // 2) * self.c2[beta][a] for a in self.A ])
        if self.k & 1 == 0:
            ay = sp.simplify(sp.cos(self.omega * self.t3 / 2) * can_2_sum(0) - sp.I * self.m_y * sp.sin(self.omega * self.t3 / 2) * can_2_sum(2) - sp.I * self.m_z * sp.sin(self.omega * self.t3 / 2) * can_2_sum(3))
        else:
            ay = sp.simplify(self._compute_can(0, (self.k - 1) // 2) * sp.cos(self.t2 / (2 * self.hbar)) - sp.I * self._compute_can(3, (self.k - 1) // 2) * sp.sin(self.t2 / (2 * self.hbar)))
        values = self._get_values(v)
        # ay = ay.subs(self.t2, values[self.t2]) # Sympy does not always make recursive substitutions correctly?
        # ay = ay.subs({ k: v if k != self.t2 for k, v in values.items() })
        ay = ay.subs(values)
        f = sp.lambdify(self.t3, ay / sp.I)
        # Numerical solution using scipy's fsolve
        t3_sol = fsolve(f, 0.01)[0] # Compute t3 from the third equations, ay == 0
        t3_step = 2 * np.pi / values[self.omega] # Compute period for t3
        t3_sol = self._find_min_pos_root(t3_sol, t3_step) # Make sure t3 is the minimum positive root of f
        t1_sol = sp.N(values[self.t1].subs({ self.t3: t3_sol })) # Compute t1 using t3
        t2_sol = sp.N(values[self.t2].subs(values).subs({ self.t1: t1_sol, self.t3: t3_sol }))
        t2_step = 2 * np.pi * values[self.hbar] # Compute period for t2
        t2_sol = self._find_min_pos_root(t2_sol, step=t2_step) # Make sure t2 is positive
        tk = 2 * t1_sol + self.k * t2_sol + (self.k - 1) * t3_sol
        self.timings[v] = [float(t) for t in (t1_sol, t2_sol, t3_sol, tk)]

    def _trivial_run(self, v: float) -> None:
        """ Special case for k=1, when t3 == 0 and the system can be solved faster """
        ft2 = sp.sin(self.omega * self.t1) * sp.cos(self.t2 / (2 * self.hbar)) - self.m_z * (1 - sp.cos(self.omega * self.t1)) * sp.sin(self.t2 / (2 * self.hbar))
        values = dict(filter(lambda x: x[0] != self.t2, self._get_values(v).items()))
        ft2 = ft2.subs(values)
        lam_ft2 = sp.lambdify(self.t2, ft2)
        t2_step = 2 * np.pi * values[self.hbar] # Compute period for t2
        t1_sol = values[self.t1]
        t2_sol = self._find_min_pos_root(fsolve(lam_ft2, 0.5)[0], t2_step)
        t3_sol = 0
        tk_sol = 2 * t1_sol + t2_sol
        total_durations = (t1_sol, t2_sol, t3_sol, tk_sol)
        self.timings[v] = [float(t) for t in total_durations]

    def _get_values(self, v: float) -> dict:    
        hbar_val = 1
        t1_val = 0.5 * ((self.theta_i - self.theta_f) / v - (self.k - 1) * self.t3)
        omega_val = np.sqrt(v ** 2 + 1 / hbar_val ** 2)
        a_coeff = self.m_z * (1 - sp.cos(self.omega * self.t3)) # A / m_z
        b_coeff = self.m_y ** 2 * ((1 - sp.cos(self.omega * self.t3)) * sp.sin(self.omega * self.t1) - sp.sin(self.omega * self.t3) * (1 - sp.cos(self.omega * self.t1))) + sp.sin(self.omega * self.t3) # B / m_z
        t2_val = 2 * self.hbar * sp.acot(-b_coeff / a_coeff)
        values = {
            self.hbar: hbar_val,
            self.omega: omega_val,
            self.t1: t1_val,
            self.m_y: -v / omega_val,
            self.m_z: 1 / (hbar_val * omega_val),
        }
        t2_val = t2_val.subs(values)
        values[self.t2] = t2_val
        return values

    def _find_min_pos_root(self, r: float, step: float) -> float:
        pos_roots = it.dropwhile(lambda x: x <= 0, it.count(start=r, step=step))
        return next(pos_roots)

    def _compute_can(self, alpha: int, n: int):
        """alpha: 0: I, 1: x, 2: y, 3: z, n = 0,1,2,..."""
        if n == 0:
            return self.c1[alpha][2]
        alpha_combinations = it.product(self.A, repeat= 2 * n)
        can = sp.simplify(sum(map(lambda a: self._compute_can_term(a, n, alpha), alpha_combinations)))
        return can
        
    def _compute_can_term(self, alphas: Iterable[int], n: int, alpha: int):
        # print(alphas)
        c01y = self.c1[alphas[0]][2]
        c120 = self.c2[alphas[1]][alphas[0]]
        ca32n_1 = self.c3[alpha][alphas[-1]]
        product_terms = []
        for j in range(1, n):
            c2j32j_1 = self.c3[alphas[2 * j]][alphas[2 * j - 1]]
            c2j_122j = self.c2[alphas[2 * j + 1]][alphas[2 * j]]
            product_terms.append(c2j32j_1 * c2j_122j)
        product_term = np.prod(product_terms)
        term = sp.simplify(c01y * c120 * product_term * ca32n_1)
        return term

    def write(self, target_path: str | None=None) -> None:
        if target_path == None:
            RESULTS_PATH = os.path.join(self.CWD, "..", "results")
            if not os.path.isdir(RESULTS_PATH):
                os.mkdir(RESULTS_PATH)
            filename = f"timings_k{self.k}_vmin{self.vmin}_vmax{self.vmax}_vstep{self.vstep}.json"
            target_path = os.path.join(RESULTS_PATH, filename)
        self.target_path = target_path
        with open(target_path, "w") as file:
            json.dump(self.timings, file)
