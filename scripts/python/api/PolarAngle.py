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
        self._tol: float = 10 ** -6
        self._set_rescaled_theta() # Sets a `self._theta_rescaled: Callable[float, float]` object field
        self._set_original_theta() # Sets a `self._theta: Callable[float, float]` object field
        
    def __call__(self, t: float, verbose: bool=False) -> float | tuple[float, bool]:
        theta, is_on = self._theta(t)
        if verbose:
            return (theta, is_on)
        return theta

    def plot(self, t_min: float, t_max: float, samples: int=200) -> None:
        """Ploting method, mostly useful for debugging"""
        
        # Sanitise t boundaries
        t_min = max(0, t_min)
        t_max = min(self._T, t_max)
        # Prepare subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
        ts = np.linspace(t_min, t_max, samples)
        ys, is_on = zip(*map(lambda t: self(t, True),ts))
        # Plot theta(t)
        ax1.plot(ts, ys, color='tab:blue', label="'on' pulse")
        ax1.plot(ts, np.where(is_on, None, ys), color='tab:orange', label="'off' pulse")
        if self.k & 1 == 1:
            ax1.plot(0.5 * self._T, 0.5 * np.pi, 'o', markerfacecolor='w', markeredgecolor='tab:orange', label="Degenerate 'off' pulse")
        ax1.legend()
        ax1.grid()
        ax1.set_title("Polar angle, $\\theta(t)$, against $t$")
        # Plot theta(tau)
        taus = np.linspace(0.0, self.T, samples)
        zs, is_on = zip(*map(lambda t: self._theta_rescaled(t, True), taus))
        ax2.plot(taus, zs, label="'on' pulse")
        ax2.plot(taus, np.where(is_on, None, zs), label="'off' pulse")
        ax2.legend()
        ax2.grid()
        ax2.set_title("Polar angle, $\\theta(\\tau)$, against $\\tau$")
        # Show plot
        plt.show()

    def _set_rescaled_theta(self) -> None:
        def theta(t: float, verbose: bool=False) -> float | tuple[float, bool]:
            is_on = True
            if t < 0.0 or t > self.T:
                raise ValueError(f"Time parameter 'tau' should be in [0.0, {self.T}], not '{t}'.")
            if t < self.t1:
                val = self.theta_i - self.v * t
                return (val, True) if verbose else val
            if t > self.T - self.t1:
                val = self.theta_f - self.v * (t - self.T)
                return (val, True) if verbose else val
            if t > self.T - self.t1 - self.t2:
                val = self.theta_f - self.v * (-self.t1)
                return (val, False) if verbose else val
            j = self._get_timings_bin(t)
            start_x = self.t1 + j * (self.t2 + self.t3)
            start_y = self.theta_i - self.v * (self.t1 + j * self.t3)
            if t < start_x + self.t2:
                return (start_y, False) if verbose else start_y
            val = start_y - self.v * (t - start_x - self.t2)
            return (val, True) if verbose else val
        self._theta_rescaled = theta

    def _get_cache(self, ts: list[float]) -> object:
        is_on = True
        cache = []
        t_prev = None
        t_0 = 0.0
        for t_i, t_f in filter(lambda tup: not Interval(*tup).is_right_of(0.5 * self.T) , zip(ts[:-1], ts[1:])):
            theta_i = self._theta_rescaled(t_i)
            theta_f = self._theta_rescaled(t_f)
            thetas = Interval(theta_f, theta_i)
            t_prev = t_0
            t_0 = self._get_next_bang(t_0, theta_i, theta_f, is_on)
            cache.append({
                'ts': Interval(t_prev, t_0),
                'thetas': thetas,
                'is_on': is_on,
            })
            is_on = not is_on
        return cache

    def _get_timings(self) -> list[float]:
        ts = [0.0, self.t1]
        for j in range(1, self.k):
            ts.append(self.t1 + j * self.t2 + (j - 1) * self.t3)
            ts.append(self.t1 + j * self.t2 + j * self.t3)
        ts.append(self.t1 + self.k * self.t2 + (self.k - 1) * self.t3)
        ts.append(self.T)
        return ts            

    def _get_original_T(self) -> float:
        t_i, t_f = self._cache[-1]['ts']
        if self.k & 1 == 0:
            return 2 * t_f
        return 2 * t_f 

    def _set_original_theta(self) -> None:
        timings = self._get_timings()
        self._cache = self._get_cache(timings)
        self._T = self._get_original_T()
        def theta(t: float) -> float:
            domain = Interval(0.0, self._T)
            if t not in domain:
                raise ValueError(f"Argument t out of range: t={t}, domain={domain}.")
            if t <= 0.5 * self._T:
                return self._get_left_half(t)
            val, is_on = self._get_left_half(self._T - t)
            return np.pi - val, is_on
        self._theta = theta

    def _get_left_half(self, t: float) -> tuple[float, bool] | None:
        is_on = True
        for c in self._cache:
            theta_i = c['thetas'].right
            theta_f = c['thetas'].left
            if t in c['ts'] and c['is_on']:
                t_i = c['ts'].left
                s_val = np.sin(theta_i) + self.v * (self._hatD(t) - self._hatD(t_i))
                val = np.pi - np.asin(s_val)
                return val, True
                # return np.pi - np.asin(np.sin(theta_i) + self.v * (self._hatD(t) - self._hatD(t_i)))
            elif t in c['ts']:
                return theta_i, False
        return None

    def _get_timings_bin(self, t: float) -> int:
       return int((t - self.t1) / (self.t2 + self.t3)) 

    def _get_next_bang(self, t_i: float, theta_i: float, theta_f: float, is_on: bool=True) -> float:
        if is_on:
            return self._get_on_timing(t_i, theta_i, theta_f)
        return self._get_off_timing(t_i, theta_i)

    def _get_off_timing(self, t_i: float, theta_i: float) -> float:
        costh = np.cos(theta_i)
        f = lambda t_f: self._hatD(t_f) - self._hatD(t_i) + self.t2 * costh
        t_f = t_i
        try:
            t_f = self._get_time_ordered_solution(f, t_i) 
        except ValueError as e:
            msg, is_eq = e.args
            if is_eq and 0.0 in Interval(costh, -costh):
                return t_f
            raise ValueError(msg)
        return t_f

    def _get_on_timing(self, t_i: float, theta_i: float, theta_f: float) -> None:
        f = lambda t_f: self._hatD(t_f) - self._hatD(t_i) - (np.sin(theta_f) - np.sin(theta_i)) / self.v
        if 0.5 * np.pi in Interval(theta_f, theta_i):
            f = lambda t_f: self._hatD(t_f) - self._hatD(t_i) - (1 - np.sin(theta_i)) / self.v
        return self._get_time_ordered_solution(f, t_i)

    def _get_time_ordered_solution(self, f, t_i) -> float:
        # sol = sp.optimize.brentq(f, t_i, t_i + 20)
        s = sp.optimize.fsolve(f, t_i)[0]
        # return sol
        if s > t_i:
            return s
        if 0.0 in Interval(s - t_i, t_i - s):
            raise ValueError(f"t_f = t_i: '{s} = {t_i}'.", True)
        raise ValueError(f"t_f < t_i: '{s} < {t_i}'.", False)

