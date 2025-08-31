# api/DynamicsSolver.py

import json
import scipy as sp
import numpy as np
from matplotlib import pyplot as plt
from typing import Callable
from tqdm import tqdm

from api.PolarAngle import PolarAngle
from utils import Interval


class DynamicsSolver:
    """Class that represents a numerical solver for the SQD-MNP system dynamics

    The dynamics are described in the rescaled time frame, which allows for a simpler expression
    of the bang-bang control function of interest. The class itself does not assume a certain shape
    for the polar angle and / or the control function, however, it should be an instance of
    `PolarAngle`."""

    def __init__(
        self,
        theta: PolarAngle | None = None,
        envelope: Callable[float, float] | None = None,
        chirp: Callable[float, float] | None = None,
        detuning: float = 0.001,
        T_1: float = np.inf,
        T_2: float = np.inf,
        N: int = 10,
        R: float = 80,
        t_0: float = 11.5,
        t_p: float = 1.5,
    ) -> None:
        self.envelope = envelope
        self.theta = theta
        self.detuning = detuning
        self.chirp = (lambda _: 0.0) if chirp == None else chirp
        self.d: Callable[float, float] = lambda t: detuning + self.chirp(t)
        self.T_1 = T_1
        self.T_2 = T_2
        self.g_1: float = 1 / T_1
        self.g_2: float = 1 / T_2
        self.N = N
        self.R = R
        self.t_0 = t_0
        self.t_p = t_p
        self._env_thresh = np.tan(0.499 * np.pi)
        self._init_params()
        _argnames = ("d", "T_1", "T_2", "N", "R", "t_0", "t_p")
        _args = (detuning, T_1, T_2, N, R, t_0, t_p)
        self.id = "_".join(map(lambda x, y: f"{x}{y}", _argnames, _args))
        self.sol: object | None = None

    def _init_params(self) -> None:
        """All constants and any system specific parameters

        Units:
        * Energy in eV
        * Length in nm
        * Time in ps
        * Charge in e(lementary charge)

        Note: In the definition of all relevant constants we assume simplified Planck(ish) units we change back to SI accordingly.
        """

        self.hbar = 6.582119569e-16
        self.s_a = 2
        self.omega_0 = 2.5
        self.omega = self.omega_0 + self.detuning
        self.alpha = 7.5
        self.eps_0 = 1
        self.mu = 0.65
        self.eps_s = 6 * self.eps_0
        self.eps_env = self.eps_0
        self.eps_m_omega = -2.278289 + 3.81264j
        self.gamma = lambda n: (self.eps_m_omega - self.eps_env) / (
            self.eps_m_omega + (n + 1) * self.eps_env / n
        )
        self.eps_effS = (2 * self.eps_env + self.eps_s) / (3 * self.eps_env)
        # G_N in Planck(ish) units
        _G_N = (
            self.mu**2
            / (self.eps_effS**2 * self.eps_env)
            * sum(
                ((n + 1) ** 2 * self.gamma(n) * self.alpha ** (2 * n + 1))
                / (self.R ** (2 * n + 4))
                for n in range(1, self.N + 1)
            )
        )
        # G_N in SI
        self.G_N = _G_N * 1e9 * 1e-12 * 1.44e-9 / self.hbar
        self.G_R = np.real(self.G_N)
        self.G_I = np.imag(self.G_N)
        self.G_tot = self.G_R + self.G_I * 1j
        # The complex component of Omega_0 (Rabi frequency amplitude)
        self.c_0 = (
            self.gamma(1) * self.alpha**3 * self.s_a / (self.eps_effS * self.R**3)
        )
        self.rabi_0 = 1.0 / self.eps_effS + self.c_0
        if self.envelope != None:
            self._f = self.envelope
        else:
            self._f = self._get_envelope()
            self._t_p = self.t_p / self.theta._T
            self._t_0 = self.t_0 - 0.5 * self.t_p
        self._normalize_envelope()
        self.Omega_0 = self.rabi_0 / (self._t_p * abs(self.rabi_0))
        self.Omega = lambda t: self.Omega_0 * self.f(t)
        self.Omega_r = lambda t: np.real(self.Omega_0) * self.f(t)
        self.Omega_i = lambda t: np.imag(self.Omega_0) * self.f(t)

    def _normalize_envelope(self) -> None:
        area = self._envelope_area()
        if area[1] > 1e-2:
            raise ValueError(
                "Integration error too large during envelope area computation: {area[1]}."
            )
        domain = Interval(self._t_0, self._t_0 + self.t_p)
        self.f = lambda t: (
            self._f((t - self._t_0) / self._t_p) * np.pi / area[0]
            if t in domain
            else 0.0
        )

    def _get_envelope(self) -> Callable[float, float]:
        g = lambda t: min(
            np.absolute(self.d(t) * np.tan(self.theta(t))), self._env_thresh
        )
        return g

    def _plot_envelope(
        self, t_span: tuple[float, float] | None = None, samples=200
    ) -> None:
        """Plotting function, mostly useful for debugging, useful when envelope is computed using a Polar angle as well."""

        if t_span == None:
            t_span = (0.0, 2 * self.t_0)
        ts = np.linspace(*t_span, samples)
        ys = [self.f(t) for t in ts]
        plt.plot(ts, ys, label="Pulse envelope")
        plt.grid()
        plt.show()

    def _integrate_envelope(
        self, t_span: tuple[float, float] | None = None
    ) -> tuple[float, float]:
        """Compute the integral of `self.f` over [*t_span] (again, mostly for debugging)"""

        # Default t_span == entire range.
        if t_span == None:
            t_span = (0.0, self.theta._T)
        result = sp.integrate.quad(self.f, *t_span, limit=200)
        return result

    def _envelope_area(self) -> tuple[float, float]:
        area = sp.integrate.quad(self._f, 0.0, self.theta._T, limit=600)
        return area

    def _get_dynamics(self, t, y, pbar=None, state=None) -> None:
        # Just for the progress bar
        if pbar != None and state != None:
            last_t, dt = state
            n = int((t - last_t) / dt)
            pbar.update(n)
            state[0] = last_t + dt * n

        # Actual system dynamics
        delta, sigma = y
        dddt = (
            self.g_1 * (1 - delta)
            + 1j * (self.Omega_r(t) - 1j * self.Omega_i(t)) * sigma
            - 1j * (self.Omega_r(t) + 1j * self.Omega_i(t)) * np.conj(sigma)
            + 4 * self.G_I * sigma * np.conj(sigma)
        )
        dsdt = (
            -self.g_2 * sigma
            + 1j * self.detuning * sigma
            + 0.5j * (self.Omega_r(t) + 1j * self.Omega_i(t)) * delta
            + 1j * (self.G_R + 1j * self.G_I) * sigma * delta
        )
        return [dddt, dsdt]

    def solve(
        self,
        t_span: tuple[float, float] | None = None,
        y0: tuple[complex, complex] = (1.0 + 0.0j, 0.0 + 0.0j),  # (delta(0), sigma(0))
        no_bar: bool = True,
        **kwargs,
    ) -> None:
        """Thin wrapper around scipy's integrate.solve_ivp().

        * t_span: time span over which the system is solved
        * y_0: initial conditions, default value (1, 0)
        * any other keyword arguments are the ones expected by scipy.integrate.solve_ivp().
        For more on kwargs see https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html.
        """

        if t_span == None:
            t_span = (0.0, 2 * self.t_0)
        if "t_eval" not in kwargs.keys():
            kwargs["t_eval"] = np.linspace(0.0, t_span[1], 200)
        DynamicsSolver._check_tspan(t_span)
        y0 = DynamicsSolver._ensure_complex(y0)
        if no_bar:
            self.sol = sp.integrate.solve_ivp(
                self._get_dynamics,
                t_span,
                y0,
                **kwargs,
            )
        else:
            with tqdm(total=1000, unit="‰") as pbar:
                self.sol = sp.integrate.solve_ivp(
                    self._get_dynamics,
                    t_span,
                    y0,
                    args=[pbar, [t_span[0], (t_span[1] - t_span[0]) / 1000]],
                    **kwargs,
                )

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

    def sol_as_dict(self) -> dict:
        if self.sol == None:
            raise TypeError(
                f"Solution of type 'None' cannot be written to file. Maybe you forgot to call 'solve()'?"
            )
        return {
            "t": [float(t) for t in self.sol.t],
            "delta": [np.real(d) for d in self.sol.y[0]],
        }

    def write(self, path: str) -> None:
        if self.sol == None:
            raise TypeError(
                f"Solution of type 'None' cannot be written to file. Maybe you forgot to call 'solve()'?"
            )
        sol_dict = {
            "t": [float(t) for t in self.sol.t],
            "delta": [np.real(d) for d in self.sol.y[0]],
            "sigma": [[np.real(s), np.imag(s)] for s in self.sol.y[1]],
        }
        with open(path, "w") as file:
            json.dump(sol_dict, file)

    def plot(self, n_t: int = 200) -> None:
        t = self.sol.t
        y = self.sol.y
        plt.plot(t, np.real(y[0]), label="$\\Delta(t)$")
        # plt.plot(t, 0.5 * (1 + np.real(y[0])), label="$\\rho_{00}(\\tau)$")
        # plt.plot(t, 0.5 * (1 - np.real(y[0])), label="$\\rho_{11}(\\tau)$")
        plt.grid()
        plt.legend()
        plt.title("SQD-MNP Dynamics Evolution")
        plt.show()
