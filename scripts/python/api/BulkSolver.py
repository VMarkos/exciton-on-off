# api/BulkSolver.py

import os
import glob
import json
import numpy as np
import itertools as it

from tqdm import tqdm

from utils import load_timings
from api.DynamicsSolver import DynamicsSolver
from api.PolarAngle import PolarAngle


class BulkSolver:
    def __init__(
        self,
        k: int,
        v: float,
        theta_i: float = np.pi - np.atan(0.1),
        theta_f: float = np.atan(0.1),
        detuning: [float] = [0.001],
        T_1: [float] = [np.inf],
        T_2: [float] = [np.inf],
        N: [int] = [10],
        R: [float] = [80],
        t_0: [float] = [11.5],  # t_p is assumed equal to t_0
    ) -> None:
        # Globals
        self.CWD = os.path.abspath(os.path.dirname(__file__))
        self.RESULTS_DIR = os.path.join(self.CWD, "..", "results")
        # Locals
        self.k = k
        self.v = v
        self.theta_i = theta_i
        self.theta_f = theta_f
        self._arg_names = ("d", "T_1", "T_2", "N", "R", "t_0")
        self._argvals = (detuning, T_1, T_2, N, R, t_0)
        args = (np.arange(*a) if len(a) == 3 else a for a in self._argvals)
        self._total_iter = np.prod(
            [int((a[1] - a[0]) / a[2]) for a in self._argvals if len(a) == 3]
        )
        self.ibulk_args = it.product(*args)
        self.timings = self._load_timings()
        self.sols = dict()
        self.id = self._get_id()

    def solve(self) -> None:
        for args in tqdm(self.ibulk_args, total=self._total_iter):
            theta = PolarAngle(
                self.timings[:3],
                self.k,
                self.v,
                self.timings[3],
                self.theta_i,
                self.theta_f,
                args[0],
                lambda _: 0.0,
            )
            chirp = lambda _: 0.0
            argnames = (a if a != "d" else "detuning" for a in self._arg_names)
            kwargs = dict(zip(argnames, args))
            kwargs["t_p"] = kwargs["t_0"]  # Hardcoding t_p for our case
            solver = DynamicsSolver(theta, chirp=chirp, **kwargs)
            solver.solve()
            sol = solver.sol_as_dict()
            self.sols[solver.id] = sol

    def write(self, filename: str = "") -> None:
        if filename == "":
            filename = f"bulk_sol_{self.id}.json"
        save_path = os.path.join(self.RESULTS_DIR, filename)
        with open(save_path, "w") as file:
            json.dump(self.sols, file)
        print(f"Results written at: {filename}")

    def _load_timings(self) -> list[float]:
        timings_path = glob.glob(
            os.path.join(self.RESULTS_DIR, f"timings_k{self.k}_*_ph0.0_t3min0.01.json")
        )[0]
        timings = load_timings(timings_path)[self.v]
        return timings

    def _get_id(self) -> str:
        argnames = ("k", "v", "d", "T_1", "T_2", "N", "R", "t_0")
        argvals = (self.k, self.v, *self._argvals)
        return "_".join(map(lambda x, y: f"{x}{y}", argnames, argvals))
