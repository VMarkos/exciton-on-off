# api/PolarAngle.py

from typing import Callable
import scipy as sp
import numpy as np
import itertools as it
from matplotlib import pyplot as plt

from utils import Interval

class PolarAngle:
    def __init__(self, timings: tuple[float, float, float], k: int, v: float, T: float, theta_i: float, theta_f: float, detuning: float, chirp: Callable[float, float]) -> None:
        self.t1, self.t2, self.t3 = timings
        self.k = k
        self.v = v
        self.T = T
        self.theta_i = theta_i
        self.theta_f = theta_f
        self._hatD = lambda t: detuning * t + chirp(t)
        self._set_rescaled_theta() # Sets a `self._theta_rescaled: Callable[float, float]` object field
        self._set_original_theta() # Sets a `self._theta: Callable[float, float]` object field
        
    def __call__(self, t: float) -> float:
        return self._theta(t)

    def plot(self, t_min: float, t_max: float, samples: int=200) -> None:
        """Ploting method, mostly useful for debugging"""
        ts = np.linspace(t_min, t_max, samples)
        ys = [ self(t) for t in ts ]
        # print(',\n'.join(f"{t}: {y}" for t, y in zip(ts, ys)))
        plt.plot(ts, ys, label="$\\theta(t)$")
        plt.legend()
        plt.title("Polar angle, $\\theta(t)$, against $t$")
        plt.show()

    def _set_rescaled_theta(self) -> None:
        def theta(t: float) -> float:
            if t < 0.0 or t > self.T:
                raise ValueError(f"Time parameter 'tau' should be in [0.0, {self.T}], not '{t}'.")
            if t < self.t1:
                return self.theta_i - self.v * t
            if t > self.T - self.t1:
                return self.theta_f - self.v * (t - self.T)
            if t > self.T - self.t1 - self.t2:
                return self.theta_f - self.v * (-self.t1)
            j = self._get_timings_bin(t)
            start_x = self.t1 + j * self.t2 + max(0, (j - 1) * self.t3)
            start_y = self.theta_i - self.v * (self.t1 + max(0, (j - 1) * self.t3))
            if t < self.t1 + j * (self.t2 + self.t3) + self.t2:
                return start_y
            return start_y - self.v * (t - start_x - self.t2)
        self._theta_rescaled = theta

    def _set_original_theta(self) -> None:
        def theta(t: float) -> float:
            next_tau = self.t1
            j = 0
            theta_i = self.theta_i
            theta_f = self._theta_rescaled(next_tau)
            is_on = True
            current_bang = 0.0
            next_bang = self._get_next_bang(current_bang, theta_i, theta_f, is_on) 
            while t > next_bang:
                current_bang = next_bang
                j += 1 if is_on else 0
                next_tau += self.t2 if is_on else self.t3 if j < self.k else self.t1
                theta_i = theta_f
                theta_f = self._theta_rescaled(next_tau)
                is_on = not is_on
                next_bang = self._get_next_bang(current_bang, theta_i, theta_f, is_on)
            theta_restricted = self._get_restricted_theta(t, current_bang, theta_i, theta_f)
            # FIXME: You are here, this prints a linear function...
            if theta_restricted == None:
                raise ValueError(f"No restricted theta value found for t={t}.")
            return theta_restricted
        self._theta = theta

    def _get_restricted_theta(self, t: float, t_i: float, theta_i: float, theta_f: float) -> float:
        interval = Interval(theta_f, theta_i)
        val = np.asin(np.sin(theta_i) + self.v * (self._hatD(t) - self._hatD(t_i)))
        # print('\t', val, interval)
        if val in interval:
            return val
        val = np.pi - val
        print('\t', val, interval)
        if val in interval:
            return val
        return None # TODO: Or maybe an error?

    def _get_timings_bin(self, t: float) -> int:
       return int((t - self.t1) / (self.t2 + self.t3)) 

    def _get_next_bang(self, t_i: float, theta_i: float, theta_f: float, is_on: bool=True) -> float:
        if is_on:
            return self._get_on_timing(t_i, theta_i, theta_f)
        return self._get_off_timing(t_i, theta_i)

    def _get_off_timing(self, t_i: float, theta_i: float) -> float:
        f = lambda t_f: self._hatD(t_f) - self._hatD(t_i) + self.t2 * np.cos(theta_i)
        return self._get_time_ordered_solution(f, t_i)

    def _get_on_timing(self, t_i, theta_i: float, theta_f: float) -> None:
        f = lambda t_f: self._hatD(t_f) - self._hatD(t_i) - (np.sin(theta_f) - np.sin(theta_i)) / self.v
        return self._get_time_ordered_solution(f, t_i)

    def _get_time_ordered_solution(self, f, t_i) -> float:
        sol = sp.optimize.fsolve(f, t_i)
        s = None
        for s in sorted(sol):
            if s > t_i:
                return s
        raise ValueError(f"t_f < t_i: '{s} < {t_i}'.")

