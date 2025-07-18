# api/LogErrorPlotter.py

import os
import sympy as sp
import numpy as np
from matplotlib import pyplot as plt
from .Logs import Logs
from tqdm import tqdm

class LogErrorPlotter:
    def __init__(self, log_path, k: int=2) -> None:
        self.logs = Logs(log_path)
        self.k = k
        self.fig = None
        self.t3 = sp.Symbol('t3')
        self.dtheta = np.pi - 2 * np.atan(0.1)
        self.save_path = ""

    def generate_plot(self) -> None:
        self.fig, ax = plt.subplots()
        for v, expr in tqdm(self.logs.values.items()):
            f = sp.lambdify(self.t3, expr)
            t3_range = np.linspace(0.01, self.dtheta / (v * (self.k - 1)), 100000)
            f_range = f(t3_range)
            ax.plot(t3_range, f_range)
    
    def save(self, filename: str) -> None:
        CWD = os.path.abspath(os.path.dirname(__file__))
        PLOTS_PATH = os.path.join(CWD, "..", "plots")
        if not os.path.isdir(PLOTS_PATH):
            os.mkdir(PLOTS_PATH)
        SAVE_PATH = os.path.join(PLOTS_PATH, filename)
        self.save_path = SAVE_PATH
        self.fig.savefig(SAVE_PATH)
