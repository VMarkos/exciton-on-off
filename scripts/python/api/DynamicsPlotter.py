# api/DynamicsPlotter.py

import os
import glob
import json
import numpy as np
import matplotlib as mpl

from matplotlib import pyplot as plt
from typing import Any, Callable
from tqdm import tqdm

from api.DynamicsSolver import DynamicsSolver
from api.PolarAngle import PolarAngle

plt.style.use('thesis.mplstyle')

class DynamicsPlotter:
    def __init__(
        self,
        kvs: dict[int, list[float]],
        theta_kwargs: dict[str, Any],
        solver_kwargs: dict[str, Any],
    ) -> None:
        self.kvs = kvs
        self.theta_kwargs = theta_kwargs
        self.solver_kwargs = solver_kwargs
        self._sols: dict[tuple(int, float), object | None] = {
            (k, v): None for k, vs in self.kvs.items() for v in vs
        }
        self._envs: dict[tuple(int, float), object | None] = {
            (k, v): None for k, vs in self.kvs.items() for v in vs
        }
        # Globals
        self.CWD = os.path.abspath(os.path.dirname(__file__))
        self.RESULTS_DIR = os.path.join(self.CWD, "..", "results")
        self.PLOTS_DIR = os.path.join(self.CWD, "..", "plots")
        self.COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        self.LINESTYLES = [k for k in mpl.lines.lineStyles.keys() if k != "None"]

    def plot_dynamics(self, filename: str = "") -> None:
        if filename == "":
            keys = ["t_0", "t_p", "R", "T_1", "T_2", "detuning"]
            sk = "_".join(f"{k}{self.solver_kwargs[k]}" for k in keys)
            filename = f"evolution_over_k{'-'.join(map(str, self.kvs.keys()))}_{sk}.pdf"
        self.fig, self.ax = plt.subplots()
        for i, (k, vs) in tqdm(enumerate(self.kvs.items())):
            for j, v in enumerate(vs):
                self._set_solution(k, v)
                self._add_sol_plot(k, v, i, j)
        self.ax.set_xlabel("$t$ ($ps$)")
        self.ax.set_ylabel("$w(t)$")
        self.ax.grid()
        self.ax.legend()
        save_path = os.path.join(self.PLOTS_DIR, filename)
        self.fig.savefig(save_path)
        print(f"Figure saved at {save_path}")

    def plot_envelopes(self, filename: str = "") -> None:
        if filename == "":
            keys = ["t_0", "t_p", "R", "T_1", "T_2", "detuning"]
            sk = "_".join(f"{k}{self.solver_kwargs[k]}" for k in keys)
            filename = f"envelopes_k{'-'.join(map(str, self.kvs.keys()))}_{sk}.pdf"
        self.fig, self.ax = plt.subplots()
        for i, (k, vs) in tqdm(enumerate(self.kvs.items())):
            for j, v in enumerate(vs):
                self._set_envelope(k, v)
                self._add_env_plot(k, v, i, j)
        self.ax.set_xlabel("$t$ ($ps$)")
        self.ax.set_ylabel("$f(t)$")
        self.ax.grid()
        self.ax.legend()
        save_path = os.path.join(self.PLOTS_DIR, filename)
        self.fig.savefig(save_path)
        print(f"Figure saved at {save_path}")

    def _add_env_plot(self, k: int, v: float, i: int, j: int) -> None:
        f, T = self._envs[(k, v)]
        ts = np.linspace(0, 1, 200)
        fs = [f(T * t) for t in ts]
        self.ax.plot(
            ts,
            fs,
            color=self.COLORS[i],
            linestyle=self.LINESTYLES[j],
            linewidth=0.5,
            label=f"$k={k}, v={v}$",
        )

    def _set_envelope(self, k: int, v: float) -> None:
        if self._envs[(k, v)] != None:
            return
        timings = self._load_timings(k, v)
        theta_i, theta_f = self.theta_kwargs["theta_i"], self.theta_kwargs["theta_f"]
        detuning, chirp = self.theta_kwargs["detuning"], self.theta_kwargs["chirp"]
        theta = PolarAngle(
            timings[:3], k, v, timings[3], theta_i, theta_f, detuning, chirp
        )
        solver = DynamicsSolver(theta=theta, **self.solver_kwargs)
        self._envs[(k, v)] = (solver._f, solver.theta._T)

    def _add_sol_plot(self, k: int, v: float, i: int, j: int) -> None:
        sol = self._sols[(k, v)]
        ts = sol.t
        ys = sol.y
        self.ax.plot(
            ts,
            np.real(ys[0]),
            color=self.COLORS[i],
            linestyle=self.LINESTYLES[j],
            linewidth=0.5,
            label=f"$k={k}, v={v}$",
        )

    def _set_solution(self, k: int, v: float) -> None:
        if self._sols[(k, v)] != None:
            return
        timings = self._load_timings(k, v)
        theta_i, theta_f = self.theta_kwargs["theta_i"], self.theta_kwargs["theta_f"]
        detuning, chirp = self.theta_kwargs["detuning"], self.theta_kwargs["chirp"]
        theta = PolarAngle(
            timings[:3], k, v, timings[3], theta_i, theta_f, detuning, chirp
        )
        solver = DynamicsSolver(theta=theta, **self.solver_kwargs)
        solver.solve()
        self._sols[(k, v)] = solver.sol

    def _load_timings(self, k: int, v: float) -> list[float]:
        # NOTE: This works ignoring phase - which, otherwise does not affect timings
        path = glob.glob(
            os.path.join(self.RESULTS_DIR, f"timings_k{k}_*ph0.0_t3min0.01.json")
        )[0]
        with open(path, "r") as file:
            timings = {float(k[:5]): v for k, v in json.load(file).items()}
        return timings[v]
