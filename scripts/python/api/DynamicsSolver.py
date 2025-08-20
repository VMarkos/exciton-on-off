# api/DynamicsSolver.py

import scipy as sp
import numpy as np

from .api.ControlFunction import PolarAngle

class DynamicsSolver:
    """Class that represents a numerical solver for the SQD-MNP system dynamics

    The dynamics are described in the rescaled time frame, which allows for a simpler expression
    of the bang-bang control function of interest. The class itself does not assume a certain shape
    for the polar angle and / or the control function, however, it should be an instance of
    `PolarAngle`."""
    
    def __init__(self,
                 theta: PolarAngle,
                 phase: float=0.0,
                 chirp: Callable[float, float] | None=None,
                 detuning: float=0.0,
                 T_1: float=np.inf,
                 T_2: float=np.inf,
                 G_N: complex=0.0 + 0.0j
            ) -> None:
        self.theta = theta
        self.phase = phase
        self.chirp = lambda _: 0.0 if chirp == None else chirp
        self.hatd: Callable[float, float] = lambda t: detuning + self.chirp(t)
        self.T_1_inv: float = 1 / T_1
        self.T_2_inv: float = 1 / T_2
        self.G_N = G_N

    def _get_dynamics(self, t, y) -> None:
        delta, sigma = y
        sinth = np.sin(self.theta(t))
        costh = np.cos(self.theta(t))
        ieiph = 1j * np.exp(1j * self.phase)
        iemiph = 1j * np.exp(-1j * self.phase)
        gni = np.imag(self.G_N)
        dddt = iemiph * sinth * sigma - ieiph * sinth * np.conj(sigma) + 4j * gni * costh * np.conj(sigma) * sigma / self.hatd + self.T_1_inv * costh * (1 - delta) / self.hatd
        dsdt = -self.T_2_inv * costh * sigma / self.hatd + ieiph * costh * np.conj(sigma) # TODO: you are here
