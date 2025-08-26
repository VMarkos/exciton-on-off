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
        ys = []
        try:
            for t in ts:
                ys.append(self(t))
        except ValueError:
            pass
        # print(',\n'.join(f"{t}: {y}" for t, y in zip(ts, ys)))
        n = len(ys)
        print(n)
        plt.plot(ts[:n], ys, label="$\\theta(t)$")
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
        timings = self._get_timings()
        cache = self._get_cache(timings)
        def theta(t: float) -> float:
            for c in cache:
                theta_or = c['theta_fn'](t)
                if theta_or in c['thetas']:
                    return theta_or
            raise ValueError('You know what') 
        self._theta = theta

    def _get_cache(self, ts: list[float]) -> object:
        is_on = True
        cache = []
        t_0 = 0.0
        for t_i, t_f in zip(ts[:-1], ts[1:]):
            taus = Interval(t_i, t_f)
            theta_i = self._theta_rescaled(t_i)
            theta_f = self._theta_rescaled(t_f)
            thetas = Interval(theta_f, theta_i)
            theta_val = lambda t: np.asin(np.sin(theta_i) + self.v * (self._hatD(t) - self._hatD(t_0)))
            if is_on:
                def _theta(t: float) -> float:
                    theta = theta_val(t)
                    for th in (theta, np.pi - theta):
                        print(th)
                        if th in thetas:
                            return th
                    raise ValueError('What?') 
                theta_fn = _theta
            else:
                theta_fn = lambda _: theta_i
            cache.append({
                'taus': taus,
                'thetas': thetas,
                'theta_fn': theta_fn,
                'is_on': is_on,
            })
            t_0 = self._get_next_bang(t_0, theta_i, theta_f, is_on)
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

    """
    def _set_original_theta(self) -> None:
        def theta(t: float) -> float:
            next_tau = self.t1
            j = 0
            theta_i = self.theta_i
            theta_f = self._theta_rescaled(next_tau)
            is_on = True
            current_bang = 0.0
            next_bang = self._get_next_bang(current_bang, theta_i, theta_f, is_on) 
            print("next tau:", next_tau, 't', t)
            while t > next_bang:
                current_bang = next_bang
                j += 1 if is_on else 0
                next_tau += self.t2 if is_on else self.t3 if j < self.k else self.t1
                print("\tnext tau:", next_tau)
                theta_i = theta_f
                theta_f = self._theta_rescaled(next_tau)
                is_on = not is_on
                print('\t', theta_i, theta_f)
                print('\tis_on', is_on)
                next_bang = self._get_next_bang(current_bang, theta_i, theta_f, is_on)
                print('\tbangs:', current_bang, next_bang)
            theta_restricted = self._get_restricted_theta(t, current_bang, theta_i, theta_f, is_on)
            if theta_restricted == None:
                raise ValueError(f"No restricted theta value found for t={t}.")
            return theta_restricted
        self._theta = theta
    """

    def _get_restricted_theta(self, t: float, t_i: float, theta_i: float, theta_f: float, is_on: bool=True) -> float:
        if not is_on:
            return theta_i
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
        # sol = sp.optimize.brentq(f, t_i, t_i + 20)
        sol = sp.optimize.fsolve(f, t_i)
        return sol[0]
        # return sol
        print(sol)
        s = None
        for s in sorted(sol):
            if s > t_i:
                return s
        raise ValueError(f"t_f < t_i: '{s} < {t_i}'.")

