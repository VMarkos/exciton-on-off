# api/TimingsTestCase.py

import sympy as sp
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
import itertools as it
import functools as ft
import json
import os
from typing import Iterable
from tqdm import tqdm # Just for the cool progress bars
import multiprocessing as mp # To parallelize things in machines that allow for it

class TimingsTestCase:
    """ Computes t1, t2, t3 and tk for given k and a range of values for v """
    def __init__(self, k: int, vmin: float=0.1, vmax: float=1.2, vstep: float=0.05, phase: float=0.00, t3_min: float=0.01, keep_logs: bool=True) -> None:
        self._init_params()
        self.k = k
        self.vmin = vmin
        self.vmax = vmax
        self.vstep = vstep
        self._phase = phase
        self.phase = phase * np.pi
        self._t3_min = t3_min
        self.t3_min = t3_min * np.pi
        self.timings: dict[float, tuple[float, float, float, float]] = dict()
        self._logs: dict = dict()
        self._keep_logs = keep_logs
        self.target_path: str = ""

    # Symbols needed for the description of the system
    def _init_params(self) -> None:
        self.t1 = sp.Symbol('t1')
        self.t2 = sp.Symbol('t2')
        self.t3 = sp.Symbol('t3')
        self.t = sp.Symbol('t')
        self.hbar = sp.Symbol("hbar")
        self.omega = sp.Symbol("omega")
        self.m_x = sp.Symbol("m_x")
        self.varphi = sp.Symbol("varphi")
        self.m_y = sp.Symbol("m_y")
        self.m_z = sp.Symbol("m_z")
        self.f01 = sp.cos(self.omega * self.t)
        self.f02 = -sp.I * self.m_x * sp.sin(self.omega * self.t)
        self.f03 = -sp.I * self.m_y * sp.sin(self.omega * self.t)
        self.f04 = -sp.I * self.m_z * sp.sin(self.omega * self.t)
        self.f05 = 1 - self.m_x ** 2 * (1 - sp.cos(self.omega * self.t))
        self.f06 = -self.m_x * self.m_y * (1 - sp.cos(self.omega * self.t))
        self.f07 = -self.m_x * self.m_z * (1 - sp.cos(self.omega * self.t))
        self.f08 = 1 - self.m_y ** 2 * (1 - sp.cos(self.omega * self.t))
        self.f09 = -self.m_y * self.m_z * (1 - sp.cos(self.omega * self.t))
        self.f10 = 1 - self.m_z ** 2 * (1 - sp.cos(self.omega * self.t))
        self.c = (
            (self.f01, self.f02, self.f03, self.f04),
            (self.f02, self.f05, self.f06, self.f07),
            (self.f03, self.f06, self.f08, self.f09),
            (self.f04, self.f07, self.f09, self.f10),
        )
        self.c1 = [ [ e.subs({ self.t: self.t1 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.c2 = [ [ e.subs({ self.t: self.t2, self.m_x: 0, self.m_y: 0, self.m_z: 1 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.c3 = [ [ e.subs({ self.t: self.t3 }) if not isinstance(e, int) else e for e in row ] for row in self.c ]
        self.cs = (self.c1, self.c2, self.c3)
        self.A = [0, 1, 2, 3]

        # Constants
        self.theta_i = np.pi - np.atan(0.1)
        self.theta_f = np.atan(0.1)

        # Path related stuff
        self.CWD = os.path.abspath(os.path.dirname(__file__))

    def run(self) -> None:
        sr = self._trivial_run if self.k == 1 else self._single_run
        vs = np.arange(self.vmin, self.vmax, self.vstep)
        pbar = tqdm(total=len(vs))
        pool = mp.Pool()
        manager = mp.Manager()
        lock = manager.Lock()
        self.timings = manager.dict()
        self._logs = manager.dict()
        for v in vs:
            pool.apply_async(sr, (v, lock, ), callback=lambda _: pbar.update())
        pool.close()
        pool.join()

    def _log(self, k, v) -> None:
        self._logs[k] = v

    def _single_run(self, v: float, lock) -> None:
        ax, ay = self._compute_off_diagonal()
        values = self._get_values(v)
        with lock:
            if "ax" not in self._logs.keys():
                self._log("ax", ax)
                self._log("ay", ay)
        ax = ax.subs(values)
        ay = ay.subs(values)
        fsp = sp.Abs(ax + sp.I * ay)
        with lock:
            self._log(v, fsp)
        f = sp.lambdify(self.t3, fsp)
        # t3_sol = self._approximate_t3_sol(v, f) # Approximate solution, by minimizing logarithmic error
        # t1_sol = sp.N(values[self.t1].subs({ self.t3: t3_sol })) # Compute t1 using t3
        ft1 = sp.lambdify(self.t3, self.t1)
        # t2_sol = sp.N(values[self.t2].subs(values).subs({ self.t1: t1_sol, self.t3: t3_sol }))
        ft2 = sp.lambdify([self.t1, self.t3], self.t2)
        # t3_sol = self._approximate_t3_sol_2(v, f, ft1, ft2) # Approximate solution, by minimizing logarithmic error
        t2_step = 2 * np.pi * values[self.hbar] # Compute period for t2
        # t2_sol = self._find_min_pos_root(t2_sol, step=t2_step) # Make sure t2 is positive
        # t2_sol = t2_sol.min()
        t1_sol, t2_sol, t3_sol = self._approximate_timings_sol(v, f, ft1, ft2, t2_step)
        tk = (self.theta_i - self.theta_f) / v + self.k * t2_sol
        with lock:
            self.timings[v] = [float(t) for t in (t1_sol, t2_sol, t3_sol, tk)]

    def _approximate_t3_sol(self, v: float, f):
        """ Compute the optimal value of t3 by minimizing log_error := log_10(abs(a_x + I * a_y)) """
        t3_min = max(1.0, 1 / (v * (self.k - 1)) - 2) * np.pi
        t3_max = (self.theta_i - self.theta_f) / (v * (self.k - 1))
        t3_range = np.linspace(t3_min, t3_max, 100000, dtype=np.float64)
        log_error = lambda t: 2 * np.log10(f(t))
        log_error_range = log_error(t3_range)
        min_i = log_error_range.argmin()
        min_t3 = t3_range[min_i]
        return min_t3

    def _approximate_timings_sol(self, v: float, f, ft1, ft2, t2_step):
        """ Compute the optimal value of t3 by minimizing log_error := log_10(abs(a_x + I * a_y)) """
        t3_min = max(1.0, 1 / (v * (self.k - 1)) - 2) * np.pi
        t3_max = (self.theta_i - self.theta_f) / (v * (self.k - 1))
        t3_range = np.linspace(t3_min, t3_max, 100000, dtype=np.float64)
        log_error = lambda t: 2 * np.log10(f(t))
        log_error_range = log_error(t3_range)
        min_t3_1, min_t3_2, min_t3 = it.tee(filter(lambda t: t < -8, log_error_range), 3)
        min_t1_1, min_t1 = it.tee(map(ft1, min_t3_1), 2)
        min_t2 = map(lambda t: self._find_min_pos_root(t, t2_step), map(ft2, min_t1_1, min_t3_2))
        t1, t2, t3 = ft.reduce(lambda x, y: x if x[1] < y[1] else y, zip(min_t1, min_t2, min_t3))
        return t1, t2, t3
    
    def _compute_off_diagonal(self):
        ax, ay = 0, 0
        can_2_sum = lambda b, beta: sum([ self._compute_can(a, (self.k - 2) // 2, beta) * self.c2[b][a] for a in self.A ])
        if self.k & 1 == 0:
            ax = sp.cos(self.omega * self.t3 / 2) * can_2_sum(0, 1) - sp.I * self.m_y * sp.sin(self.omega * self.t3 / 2) * can_2_sum(2, 1) - sp.I * self.m_z * sp.sin(self.omega * self.t3 / 2) * can_2_sum(3, 1)
            ay = sp.cos(self.omega * self.t3 / 2) * can_2_sum(0, 2) - sp.I * self.m_y * sp.sin(self.omega * self.t3 / 2) * can_2_sum(2, 2) - sp.I * self.m_z * sp.sin(self.omega * self.t3 / 2) * can_2_sum(3, 2)
        else:
            ax = self._compute_can(0, (self.k - 1) // 2, 1) * sp.cos(self.t2 / (2 * self.hbar)) - sp.I * self._compute_can(3, (self.k - 1) // 2, 1) * sp.sin(self.t2 / (2 * self.hbar))
            ay = self._compute_can(0, (self.k - 1) // 2, 2) * sp.cos(self.t2 / (2 * self.hbar)) - sp.I * self._compute_can(3, (self.k - 1) // 2, 2) * sp.sin(self.t2 / (2 * self.hbar))
        return ax, ay

    def _trivial_run(self, v: float, lock) -> None:
        """ Special case for k=1, when t3 == 0 and the system can be solved faster """
        ft2 = sp.sin(self.omega * self.t1) * sp.cos(self.t2 / (2 * self.hbar)) - self.m_z * (1 - sp.cos(self.omega * self.t1)) * sp.sin(self.t2 / (2 * self.hbar))
        values = dict(filter(lambda x: x[0] != self.t2, self._get_values(v).items()))
        ft2 = ft2.subs(values)
        lam_ft2 = sp.lambdify(self.t2, ft2)
        t2_step = 2 * np.pi * values[self.hbar] # Compute period for t2
        t1_sol = values[self.t1]
        t2_sol = self._find_min_pos_root(fsolve(lam_ft2, 0.5)[0], t2_step)
        t3_sol = 0
        tk_sol = 2 * t1_sol + self.k * t2_sol + (self.k - 1) * t3_sol
        total_durations = (t1_sol, t2_sol, t3_sol, tk_sol)
        with lock:
            self.timings[v] = [float(t) for t in total_durations]

    def _get_values(self, v: float) -> dict:    
        hbar_val = 1
        t1_val = 0.5 * ((self.theta_i - self.theta_f) / v - (self.k - 1) * self.t3)
        omega_val = np.sqrt(v ** 2 + 1 / hbar_val ** 2)
        a_matr = sp.Matrix([[ (self.m_x ** 2 + self.m_z ** 2) * (1 - sp.cos(self.omega * self.t3)), -self.m_x * sp.sin(self.omega * self.t1) + self.m_y * self.m_z * (1 - sp.cos(self.omega * self.t1)) ],
                            [ self.m_x * sp.sin(self.omega * self.t3) - self.m_y * self.m_z * (1 - sp.cos(self.omega * self.t3)), self.m_z ** 2 + (self.m_x ** 2 + self.m_y ** 2) * sp.cos(self.omega * self.t1) ]])
        b_matr = sp.Matrix([[ -self.m_z * sp.sin(self.omega * self.t3) - self.m_x * self.m_y * (1 - sp.cos(self.omega * self.t3)), self.m_y * sp.sin(self.omega * self.t1) + self.m_x * self.m_z * (1 - sp.cos(self.omega * self.t1)) ],
                            [ self.m_x * sp.sin(self.omega * self.t3) - self.m_y * self.m_z * (1 - sp.cos(self.omega * self.t3)), -self.m_z ** 2 - (self.m_x ** 2 + self.m_y ** 2) * sp.cos(self.omega * self.t1) ]])
        a_coeff = a_matr.det()
        b_coeff = b_matr.det()
        t2_val = 2 * self.hbar * sp.acot(-b_coeff / a_coeff)
        values = {
            self.hbar: hbar_val,
            self.varphi: self.phase * np.pi,
            self.omega: omega_val,
            self.t1: t1_val,
            self.m_x: v * sp.sin(self.phase) / omega_val,
            self.m_y: -v * sp.cos(self.phase) / omega_val,
            self.m_z: 1 / (hbar_val * omega_val),
        }
        t2_val = t2_val.subs(values)
        values[self.t2] = t2_val
        return values

    def _find_min_pos_root(self, r: float, step: float) -> float:
        pos_roots = it.dropwhile(lambda x: x <= 0, it.count(start=r, step=step))
        return next(pos_roots)

    def _compute_can(self, alpha: int, n: int, beta: int=2):
        """alpha: 0: I, 1: x, 2: y, 3: z, n = 0,1,2,..."""
        if n == 0:
            return self.c1[alpha][beta]
        alpha_combinations = it.product(self.A, repeat= 2 * n)
        can = sum(map(lambda a: self._compute_can_term(a, n, alpha, beta), alpha_combinations))
        return can
        
    def _compute_can_term(self, alphas: Iterable[int], n: int, alpha: int, beta: int=2):
        c01y = self.c1[alphas[0]][beta]
        c120 = self.c2[alphas[1]][alphas[0]]
        ca32n_1 = self.c3[alpha][alphas[-1]]
        product_terms = []
        for j in range(1, n):
            c2j32j_1 = self.c3[alphas[2 * j]][alphas[2 * j - 1]]
            c2j_122j = self.c2[alphas[2 * j + 1]][alphas[2 * j]]
            product_terms.append(c2j32j_1 * c2j_122j)
        product_term = np.prod(product_terms)
        term = c01y * c120 * product_term * ca32n_1
        return term

    def write(self, target_path: str | None=None) -> None:
        if target_path == None:
            RESULTS_PATH = os.path.join(self.CWD, "..", "results")
            if not os.path.isdir(RESULTS_PATH):
                os.mkdir(RESULTS_PATH)
            filename = f"timings_k{self.k}_vmin{self.vmin}_vmax{self.vmax}_vstep{self.vstep}_ph{self._phase}_t3min{self._t3_min}.json"
            target_path = os.path.join(RESULTS_PATH, filename)
        self.target_path = target_path
        with open(target_path, "w") as file:
            json.dump({k: v for k, v in sorted(self.timings.items(), key=lambda t: t[0])}, file)
        if self._keep_logs:
            with open(target_path[:-4] + "log", "w") as file:
                file.write('\n'.join(f'{k} | {v}' for k, v in self._logs.items()))
