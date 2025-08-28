# api/LogErrorPlotter.py

import os
import sympy as sp
import numpy as np
from matplotlib import pyplot as plt
from .Logs import Logs
from tqdm import tqdm

plt.rcParams["text.usetex"] = True


class LogErrorPlotter:
    def __init__(self, log_path, k: int = 2) -> None:
        self.logs = Logs(log_path)
        self.k = k
        self.fig = None
        self.t3 = sp.Symbol("t3")
        self.dtheta = np.pi - 2 * np.atan(0.1)
        self.save_path = ""

    def generate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        colors = iter(plt.cm.viridis(np.linspace(0, 1, len(self.logs.values))))
        cmap = plt.get_cmap("viridis")
        vmin = np.inf
        vmax = -np.inf
        for v, expr in tqdm(self.logs.values.items()):
            c = next(colors)
            f = sp.lambdify(self.t3, 2 * sp.log(expr, 10))
            t3_range = np.linspace(0.01, self.dtheta / (v * (self.k - 1)), 1000000)
            f_range = f(t3_range)
            ax.plot(t3_range, f_range, c=c, alpha=0.6)
            if v < vmin:
                vmin = v
            if v > vmax:
                vmax = v
        # Legends and Axes labels
        max_tick = self.dtheta / (vmin * (self.k - 1))
        x_ticks_locs = np.arange(0, max_tick, np.pi)
        x_ticks_labels = [x for x in range(len(x_ticks_locs))]
        plt.xticks(x_ticks_locs, x_ticks_labels)
        self.fig.colorbar(
            mappable=plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax)),
            ax=ax,
            orientation="vertical",
            format="%.2f",
            label="$v$",
        )
        ax.grid(axis="x")
        ax.set_xlabel("$\\tau_3/\\pi$")
        ax.set_ylabel("$\\log_{10}(1-F)=\\log_{10}|a_{y,2}|^2$")
        ax.set_title(
            f"Logarithmic Error ($k={self.k}$, $v\\in[{vmin},{round(vmax, 3)}]$)"
        )

    def save(self, filename: str) -> None:
        CWD = os.path.abspath(os.path.dirname(__file__))
        PLOTS_PATH = os.path.join(CWD, "..", "plots")
        if not os.path.isdir(PLOTS_PATH):
            os.mkdir(PLOTS_PATH)
        SAVE_PATH = os.path.join(PLOTS_PATH, filename)
        self.save_path = SAVE_PATH
        self.fig.savefig(SAVE_PATH)
