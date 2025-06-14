# api/TimingsPlotter.py

import json
import numpy as np
import matplotlib.pyplot as plt

class TimingsPlotter:
    def __init__(self, timings_path: str, k: int) -> None:
        with open(timings_path, "r") as file:
            self.timings: dict[float, list[float, float, float]] = json.load(file)
        self.k: int = k
        self.plot = None

    def generate_plot(self) -> None:
        fig, ax = plt.subplots()
        vs, t1, t2, t3, tk = zip(*[ [k, *v] for k, v in map(lambda t: (float(t[0]), [float(x) for x in t[1]]), self.timings.items()) ])
        vs = np.fromiter([ round(v, 3) for v in vs ], float)
        ax.plot(vs, t1, label="$\\tau_1$")
        ax.plot(vs, t2, label="$\\tau_2$")
        ax.plot(vs, t3, label="$\\tau_3$")
        ax.plot(vs, tk, label="$T_k$")
        ax.legend()
        plt.show()

    def save(self, target_path: str) -> None:
        ...
