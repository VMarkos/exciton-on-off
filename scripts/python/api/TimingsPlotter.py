# api/TimingsPlotter.py

import json
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = True

class TimingsPlotter:
    def __init__(self, timings_path: str, k: int) -> None:
        with open(timings_path, "r") as file:
            self.timings: dict[float, list[float, float, float]] = json.load(file)
        self.k: int = k
        self.fig = None
        self.save_path = ""

    def generate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        vs, t1, t2, t3, tk = zip(*[ [k, *v] for k, v in map(lambda t: (float(t[0]), [float(x) for x in t[1]]), sorted(self.timings.items(), key=lambda i: i[0])) ])
        # Normalize time values by dividing by pi
        t1, t2, t3, tk = tuple([x / np.pi for x in t] for t in (t1, t2, t3, tk))
        # vs = np.fromiter([ round(v, 3) for v in vs ], float)
        pos, n_pos = self._split_pos((vs, t1, t2, t3, tk), 1)
        vs, t1, t2, t3, tk = pos
        neg_times = bool(tuple(n_pos))
        if neg_times:
            nvs, nt1, nt2, nt3, ntk = n_pos
        ax.plot(vs, t1, label="$\\tau_1$")
        ax.plot(vs, t2, label="$\\tau_2$")
        ax.plot(vs, t3, label="$\\tau_3$")
        ax.plot(vs, tk, label="$T_k$")
        y_bot, y_top = ax.get_ylim()
        if neg_times:
            ax.set_xlim(0, max(nvs[-1], vs[-1]) + 0.01)
            ax.add_patch(plt.Rectangle((nvs[0], y_bot), nvs[-1] - nvs[0], y_top - y_bot, fc=(1,0,0,0.1), lw=0))
        ax.grid()
        ax.set_xlabel("$v$", fontsize=16)
        ax.set_ylabel("$\\tau/\\hbar\\pi$", fontsize=16)
        ax.set_title(f"Candidate Optimal Timings for $k={self.k}$")
        ax.legend()

    def _split_pos(self, data: tuple, i: int) -> tuple:
        pos, n_pos = [], []
        for d in zip(*data):
            (pos if d[i] > 0 else n_pos).append(d)
        return (tuple(zip(*pos)), tuple(zip(*n_pos)))

    def save(self, filename: str) -> None:
        CWD = os.path.abspath(os.path.dirname(__file__))
        PLOTS_PATH = os.path.join(CWD, "..", "plots")
        if not os.path.isdir(PLOTS_PATH):
            os.mkdir(PLOTS_PATH)
        SAVE_PATH = os.path.join(PLOTS_PATH, filename)
        self.save_path = SAVE_PATH
        self.fig.savefig(SAVE_PATH)


class MinTimingsPlotter(TimingsPlotter):
    def __init__(self, timings_paths, ks: list[int]) -> None:
        self.ks = ks
        all_timings = []
        for path in timings_paths:
            with open(path, 'r') as file:
                all_timings.append([ tuple([float(k)] + v) for k, v in sorted(json.load(file).items(), key=lambda i: i[0]) ])
        self.timings = map(self._get_min_timing, *all_timings)

    def _get_min_timing(self, *ts) -> tuple[float, float]:
        arg_min = (np.inf, np.inf)
        for t in ts:
            if t[-1] is not None and t[-1] >= 0 and t[-1] < arg_min[1]:
                arg_min = (t[0], t[-1])
        return arg_min

    def generate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        # Normalize time values by dividing by pi
        vs, tk = zip(*self.timings)
        tk = [x / np.pi for x in tk]
        ax.plot(vs, tk, label="$\min T_k$")
        ax.grid()
        ax.set_xlabel("$v$", fontsize=16)
        ax.set_ylabel("$\\tau/\\hbar\\pi$", fontsize=16)
        lbrace = "\\{"
        rbrace = "\\}"
        ax.set_title(f"Optimal Timings for $k\\in {lbrace}{','.join(map(str, self.ks))}{rbrace}$")
        ax.legend()
