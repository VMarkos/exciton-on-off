# api/BulkSolver.py

import os
import json
import itertools as it

from api.DynamicsSolver import DynamicsSolver

class BulkSolver:
    def __init__(
        self,
        theta: PolarAngle,
        chirp: Callable[float, float]=lambda _: 0.0,
        detuning: [float]=[0.001],
        T_1: [float]=[np.inf],
        T_2: [float]=[np.inf],
        N: [int]=[10],
        R: [float]=[80],
        t_0: [float]=[11.5],
        t_p: [float]=[11.5],
    ) -> None:
        pass
