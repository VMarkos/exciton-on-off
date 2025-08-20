# api/ControlFunction.py

from typing import Callable, Iterable
import scipy as sp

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

        self._check_input(timings, k, v)
        total_duration = self._get_total_duration(timings)
        def control_function(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(f"Time parameter 't' should be in [0, {total_duration}], not '{t}'.")
            if t <= timings[0] or t > total_duration - timings[0]:
                return v
            if t > total_duration - timings[0] - timings[1]:
                return 0.0
            j = self._get_timings_bin(timings, t)
            if t <= timings[0] + j * (timings[1] + timings[2]) + timings[1]:
                return 0.0
            return v
        return cls(control_function)

    def _get_timings_bin(self, timings: tuple[float, float, float], t: float) -> int:
        return int((t - timings[0]) / (timings[1] + timings[2]))

    def _get_total_duration(self, timings: tuple[float, float, float]) -> float:
        return 2 * timings[0] + k * timings[1] + (k - 1) * timings[2]

    # Input checks
    def _check_input(self, timings: tuple[float, float, float], k: int, v: float) -> None:
        self._check_k(k)
        self._check_v(v)
        for i, t in enumerate(timings):
            self._check_timing(t, f"t{i}")

    def _check_k(self, k: int) -> None:
        if k < 1:
            raise ValueError(f"Value for 'k' should be >= 1 and not '{k}'")

    def _check_timing(self, t: float, name: str) -> None:
        if t <= 0.0:
            raise ValueError(f"Timing parameter {name} should be positive and not '{t}'.")

    def _check_v(self, v: float) -> None:
        if v <= 0.0:
            raise ValueError(f"Maximum control function amplitude, v, should be positive, not '{v}'.")

class PolarAngle(ControlFunction):
    def __init__(self, control_function: Callable[float, float], theta_i: float, theta_f: float, integrate: bool=True) -> None:
        super(control_function)
        self.theta_i = theta_i
        self.theta_f = theta_f
        self.theta: Callable[float, float] = self._get_theta()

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

    @classmethod
    def from_timings(cls, timings: tuple[float, float, float], theta_i: float, theta_f: float, k: int) -> "PolarAngle":
        """Construct a `PolarAngle` instance from optimal timings and k
        
        Same structure as with its parent class `ControlFunction`, just computes the integral of u(t)"""

        self._check_input()
        total_duration = self._get_total_duration(timings)
        slope = (self.theta_f - self.theta_i) / (total_duration - k * timings[1])
        def theta(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(f"Time parameter 't' should be in [0, {total_duration}], not '{t}'.")
            if t <= timings[0]:
                return theta_i + slope * t
            if t > total_duration - timings[0]:
                return self.theta_f + slope * (t - total_duration)
            if t > total_duration - timings[0] - timings[1]:
                return self.theta_f + slope * (timings[0] - total_duration)
            j = self._get_timings_bin(timings, t)
            start_x = timings[0] + j * timings[1] + (j - 1) * timings[2]
            start_y = self.theta_i + slope * (timings[0] + (j - 1) * timings[2])
            if t <= timings[0] + j * (timings[1] + timings[2]) + timings[1]:
                return start_y
            return start_y + slope * (t - start_x)
        return cls(theta, theta_i, theta_f, False)
