# api/TimingsPlotter.py

import json
import os
import glob
import numpy as np
import itertools as it
import matplotlib as mpl
import matplotlib.pyplot as plt

from fractions import Fraction

plt.style.use("thesis.mplstyle")


class TimingsPlotter:
    def __init__(self, timings_path: str, k: int, vmin: float, vmax: float) -> None:
        with open(timings_path, "r") as file:
            self.timings: dict[float, list[float, float, float]] = json.load(file)
        self.k: int = k
        self.vmin = vmin
        self.vmax = vmax
        self.fig = None
        self.save_path = ""

    def generate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        vs, t1, t2, t3, tk = zip(
            *[
                [k, *v]
                for k, v in filter(
                    lambda t: t[0] <= self.vmax and t[0] >= self.vmin,
                    map(
                        lambda t: (float(t[0]), [float(x) for x in t[1]]),
                        sorted(self.timings.items(), key=lambda i: i[0]),
                    ),
                )
            ]
        )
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
            ax.add_patch(
                plt.Rectangle(
                    (nvs[0], y_bot),
                    nvs[-1] - nvs[0],
                    y_top - y_bot,
                    fc=(1, 0, 0, 0.1),
                    lw=0,
                )
            )
        ax.grid()
        ax.set_xlabel("$v$", fontsize=16)
        ax.set_ylabel("$\\tau/\\pi$", fontsize=16)
        # ax.set_title(f"Candidate Optimal Timings for $k={self.k}$")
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
    def __init__(
        self,
        timings_paths,
        ks: list[int],
        acc: int = 3,
        ymin: float = -0.1,
        ymax: float = 20.0,
        aggr: bool = True,
        log: bool = True,
    ) -> None:
        self.ks = ks
        self._acc = acc
        self._ymin = ymin
        self._ymax = ymax
        self._aggr = aggr
        all_timings = dict()
        for path in timings_paths:
            with open(path, "r") as file:
                for v, ts in json.load(file).items():
                    fv = round(float(v), self._acc)
                    if fv not in all_timings.keys():
                        all_timings[fv] = [ts[-1]]
                    else:
                        all_timings[fv].append(ts[-1])
        self.timings = {
            v: self._get_min_timing(ts)
            for v, ts in sorted(all_timings.items(), key=lambda t: t[0])
        }
        if log:
            self._save_logs()

    def _save_logs(self) -> None:
        CWD = os.path.abspath(os.path.dirname(__file__))
        LOGS_PATH = os.path.join(CWD, "..", "logs")
        if not os.path.isdir(LOGS_PATH):
            os.mkdir(LOGS_PATH)
        log_name = f"ks{'-'.join(map(str, self.ks))}_acc{self._acc}_ymin{self._ymin}_ymax{self._ymax}_aggr{self._aggr}_logs.json"
        SAVE_PATH = os.path.join(LOGS_PATH, log_name)
        with open(SAVE_PATH, "w") as logfile:
            json.dump(self.timings, logfile)

    def _get_min_timing(self, ts) -> tuple[float, float]:
        min_i, min_t = min(enumerate(ts), key=lambda x: x[1])
        return min_i, min_t

    def _generate_aggregate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        vs, tks = zip(*self.timings.items())
        min_is, tk = zip(*tks)
        tk = [x / np.pi for x in tk]
        ax.grid()
        ax.plot(vs, tk, label="$\\min T_k$")
        ax.set_xlabel("$v$", fontsize=16)
        ax.set_ylabel("$\\tau/\\pi$", fontsize=16)
        lbrace = "\\{"
        rbrace = "\\}"
        """
        ax.set_title(
            f"Optimal Timings for $k\\in {lbrace}{','.join(map(str, self.ks))}{rbrace}$"
        )
        """
        ax.legend()
        plt.ylim([self._ymin, self._ymax])

    def generate_plot(self) -> None:
        if self._aggr:
            self._generate_aggregate_plot()
            return
        self.fig, ax = plt.subplots()
        # Normalize time values by dividing by pi
        vs, tks = zip(*self.timings.items())
        min_is, tk = zip(*tks)
        tk = [x / np.pi for x in tk]
        ds = it.groupby(zip(vs, min_is, tk), lambda x: x[1])
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        # pv, pt = [], []
        for i, d in ds:
            ivs, imin, itk = zip(*d)
            ivs = list(ivs)
            itk = list(itk)
            ax.plot(
                ivs, itk, ".", color=colors[i], label=f"argmin$T_k=\\tau_{self.ks[i]}$"
            )
            # pv = [ivs[-1]]
            # pt = [itk[-1]]
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(sorted(zip(labels, handles), key=lambda x: x[0]))
        """
        ax.plot(vs, tk, label="$\min T_k$", color=colors[min_is])
        """
        ax.grid()
        ax.set_xlabel("$v$", fontsize=16)
        ax.set_ylabel("$\\tau/\\pi$", fontsize=16)
        lbrace = "\\{"
        rbrace = "\\}"
        """
        ax.set_title(
            f"Optimal Timings for $k\\in {lbrace}{','.join(map(str, self.ks))}{rbrace}$"
        )
        """
        ax.legend(by_label.values(), by_label.keys())
        plt.ylim([self._ymin, self._ymax])


class BulkMinTimingsPlotter(TimingsPlotter):
    def __init__(self, ks: list[int], phases: list[float]) -> None:
        self.ks = ks
        self.phases = phases
        self._ymin = -0.1
        self._ymax = 10.0
        # Globals
        self.CWD = os.path.abspath(os.path.dirname(__file__))
        self.RESULTS_DIR = os.path.join(self.CWD, "..", "results")
        # Compute min timings
        self._load_results()

    def _load_results(self) -> None:
        self.ph_paths = dict()
        for ph in self.phases:
            pp = glob.glob(
                os.path.join(self.RESULTS_DIR, f"timings*ph{ph}_t3min0.01.json")
            )
            paths = sorted(
                [
                    p
                    for p in glob.glob(
                        os.path.join(self.RESULTS_DIR, f"timings*ph{ph}_t3min0.01.json")
                    )
                    if float(os.path.basename(p)[9]) in self.ks
                ]
            )
            self.ph_paths[ph] = paths

    def _add_lineplot(
        self,
        plotter: MinTimingsPlotter,
        ph: float,
        linestyle: tuple[int, tuple[int, int]],
    ) -> None:
        vs, tks = zip(*plotter.timings.items())
        min_is, tk = zip(*tks)
        tk = [x / np.pi for x in tk]
        enum, denom = Fraction(ph).as_integer_ratio()
        pi_frac = f"\\pi/{denom}" if enum == 1 else f"{enum}\\pi/{denom}"
        label = "0.0" if ph == 0.0 else "\pi" if ph == 1.0 else pi_frac
        self.ax.plot(vs, tk, label=f"$\\phi={label}$", linestyle=linestyle, alpha=0.6)

    def generate_plot(self) -> None:
        self.fig, self.ax = plt.subplots()
        plotters = {
            ph: MinTimingsPlotter(ps, self.ks) for ph, ps in self.ph_paths.items()
        }
        n_phases = len(self.phases)
        ls_base = 2
        linestyles = [
            (ls_base * i, (ls_base, int(n_phases / 2) * ls_base))
            for i in range(n_phases)
        ]
        for (ph, plotter), ls in zip(plotters.items(), linestyles):
            self._add_lineplot(plotter, ph, ls)
        self.ax.set_xlabel("$v$", fontsize=16)
        self.ax.set_ylabel("$\\tau/\\pi$", fontsize=16)
        self.ax.grid()
        lbrace = "\\{"
        rbrace = "\\}"
        """
        self.ax.set_title(
            f"Optimal Timings for $k\\in {lbrace}{','.join(map(str, self.ks))}{rbrace}$"
        )
        """
        leg = self.ax.legend()
        for l in leg.get_lines():
            l.set_linestyle("--")
        plt.ylim([self._ymin, self._ymax])
