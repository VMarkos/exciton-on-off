# api/BulkPlotter.py

import os
import json
import numpy as np

from typing import Callable

from matplotlib import pyplot as plt

plt.style.use("thesis.mplstyle")


class BulkPlotter:
    def __init__(self, bulk_path: str, units: list[str]) -> None:
        with open(bulk_path, "r") as file:
            self.bulk_res = json.load(file)
        self.units = units
        self._id: str = os.path.basename(bulk_path)[:-5]
        self.fig = None
        # Globals
        self.CWD = os.path.abspath(os.path.dirname(__file__))
        self.PLOTS_DIR = os.path.join(self.CWD, "..", "plots")

    def plot(
        self,
        x_dim: str,
        y_dim: str,
        z_dim: Callable,
        filename: str = "",
        tight_bar: bool = False,
    ) -> None:
        if filename == "":
            filename = f"bulk_plot_{x_dim}_{y_dim}_{self._id}.pdf"
        self.fig, self.ax = plt.subplots()
        xs, ys, zs = zip(
            *(
                (*self._extract_dims(k, x_dim, y_dim), z_dim(v))
                for k, v in self.bulk_res.items()
            )
        )
        xs = np.array(list(dict.fromkeys(xs)), dtype=np.float64)
        ys = np.array(list(dict.fromkeys(ys)), dtype=np.float64)
        zs = np.reshape(np.array(zs), shape=(len(ys), len(xs)))
        z_min, z_max = -1.0, 1.01
        if tight_bar:
            z_min, z_max = zs.min(), zs.max()
        c = self.ax.pcolormesh(
            xs,
            ys,
            zs,
            cmap="viridis",
            vmin=z_min,
            vmax=z_max,
            shading="nearest",
            edgecolor="face",
        )
        self.ax.axis([min(xs), max(xs), min(ys), max(ys)])
        dim_map = lambda d: '\\delta' if d == 'd' else d
        self.ax.set_xlabel(f"${dim_map(x_dim)}\ ({self.units[0]})$")
        self.ax.set_ylabel(f"${dim_map(y_dim)}\ ({self.units[1]})$")
        self.fig.colorbar(c, ax=self.ax)
        save_path = os.path.join(self.PLOTS_DIR, filename)
        self.fig.savefig(save_path)
        print(f"Figure saved at {save_path}")

    def _extract_dims(self, b_id: str, *dims) -> tuple[float]:
        args = self._id_to_args(b_id)
        return tuple(args[d] for d in dims)
        # return tuple(v for k, v in args.items() if k in dims)

    def _id_to_args(self, b_id: str) -> dict[str, float]:
        args_str = b_id.split("_")
        args = {
            "d": float(args_str[0][1:]),
            "T_1": float(args_str[2][1:]),
            "T_2": float(args_str[4][1:]),
            "R": float(args_str[6][1:]),
            "t_0": float(args_str[8][1:]),
        }
        return args
