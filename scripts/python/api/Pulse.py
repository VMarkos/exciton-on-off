# api/Pulse.py

from typing import Callable, Iterable

class ControlFunction:
    def __init__(self, control_function: Callable[float, float]) -> None:
        self.control_function = control_function

    def __call__(self, t: float) -> float:
        return self.pulse_function(t)

    @classmethod
    def from_timings(cls, timings: tuple[float, float, float], k: int, v: float) -> "Pulse":
        """ Function constructing a `ControlFunction` from timings values and k

        * `timings`: Corresponds to optimal timings, t1, t2, and t3.
        * `k`: corresponds to the number of intermediate 'off' pulses (at least 1)."""

        self._check_input(timings, k, v)
        total_duration = 2 * timings[0] + k * timings[1] + (k - 1) * timings[2]
        def pulse_function(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(f"Time parameter 't' should be in [0, {total_duration}], not '{t}'.")
            # TODO: implement this if statement
        return cls(control_function)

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
