# api/ControlFunction.py

from typing import Callable, Iterable
import scipy as sp
import numpy as np
from matplotlib import pyplot as plt

class ControlFunction:
    def __init__(self, control_function: Callable[float, float]) -> None:
        self.control_function = control_function

    def __call__(self, t: float) -> float:
        return self.control_function(t)

    @classmethod
    def from_timings(cls, timings: tuple[float, float, float], k: int, v: float) -> "Pulse":
        """ Function constructing a `ControlFunction` from timings values and k

        * `timings`: Corresponds to optimal timings, t1, t2, and t3.
        * `k`: corresponds to the number of intermediate 'off' pulses (at least 1)."""

        ControlFunction._check_input(timings, k, v)
        total_duration = ControlFunction._get_total_duration(timings, k)
        def control_function(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(f"Time parameter 't' should be in [0, {total_duration}], not '{t}'.")
            if t <= timings[0] or t > total_duration - timings[0]:
                return v
            if t > total_duration - timings[0] - timings[1]:
                return 0.0
            j = ControlFunction._get_timings_bin(timings, t)
            if t <= timings[0] + j * (timings[1] + timings[2]) + timings[1]:
                return 0.0
            return v
        return cls(control_function)

    @staticmethod
    def _get_timings_bin(timings: tuple[float, float, float], t: float) -> int:
        return int((t - timings[0]) / (timings[1] + timings[2]))

    @staticmethod
    def _get_total_duration(timings: tuple[float, float, float], k: int) -> float:
        return 2 * timings[0] + k * timings[1] + (k - 1) * timings[2]

    # Input checks
    @staticmethod
    def _check_input(timings: tuple[float, float, float], k: int, v: float) -> None:
        ControlFunction._check_k(k)
        ControlFunction._check_v(v)
        for i, t in enumerate(timings):
            ControlFunction._check_timing(t, f"t{i}")

    @staticmethod
    def _check_k(k: int) -> None:
        if k < 1:
            raise ValueError(f"Value for 'k' should be >= 1 and not '{k}'")

    @staticmethod
    def _check_timing(t: float, name: str) -> None:
        if t <= 0.0:
            raise ValueError(f"Timing parameter {name} should be positive and not '{t}'.")

    @staticmethod
    def _check_v(v: float) -> None:
        if v <= 0.0:
            raise ValueError(f"Maximum control function amplitude, v, should be positive, not '{v}'.")

    def plot(self, t_min: float, t_max: float, samples: int=200) -> None:
        """Ploting method, mostly useful for debugging"""
        ts = np.linspace(t_min, t_max, samples)
        ys = [ self(t) for t in ts ]
        plt.plot(ts, ys, label="Control Function")
        plt.legend()
        plt.title("Control Function against $\\tau$")
        plt.show()

class PolarAngle(ControlFunction):
    def __init__(self, control_function: Callable[float, float], theta_i: float, theta_f: float, integrate: bool=True) -> None:
        super().__init__(control_function)
        self.theta_i = theta_i
        self.theta_f = theta_f
        self.theta: Callable[float, float] = self._get_theta(integrate)

    def _get_theta(self, integrate: bool) -> Callable[float, float]:
        if not integrate:
            return self.control_function
        def theta(t: float) -> float:
            theta_val = self.theta_i - sp.integrate.quad(self.control_function, 0, t)
            if theta_val < self.theta_f or theta_val > self.theta_i:
                raise ValueError(f"Polar angle value '{theta_val}' out of bounds: [{self.theta_i}, {self.theta_f}].")
            return theta_val
        return theta

    def __call__(self, t: float) -> float:
        return self.theta(t)

    @staticmethod
    def _check_input(timings: tuple[float, float, float], k: int) -> None:
        PolarAngle._check_k(k)
        for i, t in enumerate(timings):
            PolarAngle._check_timing(t, f"t{i}")

    @classmethod
    def from_timings(cls, timings: tuple[float, float, float], theta_i: float, theta_f: float, k: int) -> "PolarAngle":
        """Construct a `PolarAngle` instance from optimal timings and k
        
        Same structure as with its parent class `ControlFunction`, just computes the integral of u(t)"""

        PolarAngle._check_input(timings, k)
        total_duration = PolarAngle._get_total_duration(timings, k)
        slope = (theta_f - theta_i) / (total_duration - k * timings[1])
        def theta(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(f"Time parameter 't' should be in [0, {total_duration}], not '{t}'.")
            if t <= timings[0]:
                return theta_i + slope * t
            if t > total_duration - timings[0]:
                return theta_f + slope * (t - total_duration)
            if t > total_duration - timings[0] - timings[1]:
                return theta_f + slope * (-timings[0])
            j = PolarAngle._get_timings_bin(timings, t)
            start_x = timings[0] + j * timings[1] + max(0, (j - 1) * timings[2])
            start_y = theta_i + slope * (timings[0] + max(0, (j - 1) * timings[2]))
            if t <= timings[0] + j * (timings[1] + timings[2]) + timings[1]:
                return start_y
            return start_y + slope * (t - start_x - timings[1])
        return cls(theta, theta_i, theta_f, False)
