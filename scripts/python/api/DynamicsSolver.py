# api/DynamicsSolver.py

import json
import scipy as sp
import numpy as np
from matplotlib import pyplot as plt
from typing import Callable

from api.PolarAngle import PolarAngle
from tqdm import tqdm


class DynamicsSolver:
    """Class that represents a numerical solver for the SQD-MNP system dynamics

    The dynamics are described in the rescaled time frame, which allows for a simpler expression
    of the bang-bang control function of interest. The class itself does not assume a certain shape
    for the polar angle and / or the control function, however, it should be an instance of
    `PolarAngle`."""

    def __init__(
        self,
        theta: PolarAngle,
        phase: float = 0.0,
        chirp: Callable[float, float] | None = None,
        detuning: float = 0.001,
        T_1: float = np.inf,
        T_2: float = np.inf,
        N: int = 20,
    ) -> None:
        self.theta = theta
        self.phase = phase
        self.chirp = (lambda _: 0.0) if chirp == None else chirp
        self.detuning: Callable[float, float] = lambda t: detuning + self.chirp(t)
        self.T_1: float = T_1
        self.T_2: float = T_2
        self.G_N = self._compute_G_N(N)
        self.hbar = 6.582119569e-16
        self.rabi_frequency = lambda t: 1e-2 * np.sin(0.5 / self.hbar * t)
        # self.rabi_frequency = self._get_rabi_frequency()
        self.sol: object | None = None

    def _get_rabi_frequency(self) -> Callable[float, float]:
        omega = lambda t: self.detuning(t) * np.tan(self.theta(t))
        return omega

    def _get_dynamics(self, t, y, pbar, state) -> None:
        # Just for the progress bar
        last_t, dt = state
        n = int((t - last_t) / dt)
        pbar.update(n)
        state[0] = last_t + dt * n

        # Actual system dynamics
        delta, sigma = y
        omega = self.rabi_frequency(t)
        delta = self.detuning(t)
        gni = np.imag(self.G_N)
        dddt = (
            1j * np.conj(omega) * sigma
            - 1j * omega * np.conj(sigma)
            + 4j * gni * np.conj(sigma) * sigma
            + (1 - delta) / self.T_1
        )
        dsdt = (
            -sigma / self.T_2
            + 1j * delta * np.conj(sigma)
            + 0.5j * omega * delta
            + 1j * self.G_N * sigma * delta
        )
        return [dddt, dsdt]

    def solve(
        self,
        t_span: tuple[float, float],
        y0: tuple[complex, complex] = (1.0 + 0.0j, 0.0 + 0.0j),  # (delta(0), sigma(0))
        **kwargs,
    ) -> None:
        """Thin wrapper around scipy's integrate.solve_ivp().

        * t_span: time span over which the system is solved
        * y_0: initial conditions, default value (1, 0)
        * any other keyword arguments are the ones expected by scipy.integrate.solve_ivp().
        For more on kwargs see https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html.
        """

        DynamicsSolver._check_tspan(t_span)
        y0 = DynamicsSolver._ensure_complex(y0)
        with tqdm(total=1000, unit="‰") as pbar:
            self.sol = sp.integrate.solve_ivp(
                self._get_dynamics,
                t_span,
                y0,
                args=[pbar, [t_span[0], (t_span[1] - t_span[0]) / 1000]],
                **kwargs,
            )

    def _compute_G_N(self, N: int = 20) -> complex:
        return 0.0  # FIXME: Implement this

    @staticmethod
    def _check_tspan(t_span) -> None:
        if len(t_span) != 2:
            raise ValueError(f"'t_span' length should be exactly 2, not {len(t_span)}.")
        if t_span[0] >= t_span[1]:
            raise ValueError(
                f"t_span should have the shape (t_i, t_f), with t_i < t_f, not ({t_span[0]}, {t_span[1]})."
            )

    @staticmethod
    def _ensure_complex(ys: tuple) -> tuple[complex]:
        return tuple(complex(y) for y in ys)

    def write(self, path: str) -> None:
        if self.sol == None:
            raise TypeError(
                f"Solution of type 'None' cannot be written to file. Maybe you forgot to call 'solve()'?"
            )
        # FIXME: We should store complex values!
        sol_dict = {
            "t": [float(t) for t in self.sol.t],
            "delta": [float(d) for d in self.sol.y[0]],
            "sigma": [float(s) for s in self.sol.y[1]],
        }
        with open(path, "w") as file:
            json.dump(sol_dict, file)

    def plot(self, t_span, n_t: int = 200) -> None:
        # FIXME: What if dense_output=False?
        # print("t_span:", t_span)
        # self.theta.plot(*t_span)
        self._check_tspan(t_span)
        t = np.linspace(*t_span, n_t)
        t = self.sol.t
        y = self.sol.y
        plt.plot(t, y[0], label="$\\Delta(\\tau)$")
        plt.plot(
            t,
            np.real(y[1]),
            alpha=0.5,
            linestyle="dashed",
            label="${\\rm Re}\\sigma(\\tau)$",
        )
        plt.plot(
            t,
            np.imag(y[1]),
            alpha=0.5,
            linestyle="dashed",
            label="${\\rm Im}\\sigma(\\tau)$",
        )
        plt.plot(t, abs(y[1]), alpha=0.5, label="$|\\sigma(\\tau)|$")
        plt.legend()
        plt.title("SQD-MNP Dynamics Evolution")
        plt.show()
