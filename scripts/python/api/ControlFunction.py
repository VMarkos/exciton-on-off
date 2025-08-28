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
    def from_timings(
        cls, timings: tuple[float, float, float], k: int, v: float
    ) -> "Pulse":
        """Function constructing a `ControlFunction` from timings values and k

        * `timings`: Corresponds to optimal timings, t1, t2, and t3.
        * `k`: corresponds to the number of intermediate 'off' pulses (at least 1)."""

        ControlFunction._check_input(timings, k, v)
        total_duration = ControlFunction._get_total_duration(timings, k)

        def control_function(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(
                    f"Time parameter 't' should be in [0, {total_duration}], not '{t}'."
                )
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
            raise ValueError(
                f"Timing parameter {name} should be positive and not '{t}'."
            )

    @staticmethod
    def _check_v(v: float) -> None:
        if v <= 0.0:
            raise ValueError(
                f"Maximum control function amplitude, v, should be positive, not '{v}'."
            )

    def plot(self, t_min: float, t_max: float, samples: int = 200) -> None:
        """Ploting method, mostly useful for debugging"""
        ts = np.linspace(t_min, t_max, samples)
        ys = [self(t) for t in ts]
        # print(',\n'.join(f"{t}: {y}" for t, y in zip(ts, ys)))
        plt.plot(ts, ys, label="Control Function")
        plt.legend()
        plt.title("Control Function against $\\tau$")
        plt.show()


class PolarAngle(ControlFunction):
    def __init__(
        self,
        control_function: Callable[float, float],
        theta_i: float,
        theta_f: float,
        integrate: bool = True,
    ) -> None:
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
                raise ValueError(
                    f"Polar angle value '{theta_val}' out of bounds: [{self.theta_i}, {self.theta_f}]."
                )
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
    def from_timings(
        cls,
        timings: tuple[float, float, float],
        theta_i: float,
        theta_f: float,
        k: int,
        original_time: bool = True,
        **kwargs,
    ) -> "PolarAngle":
        """Construct a `PolarAngle` instance from optimal timings and k

        Same structure as with its parent class `ControlFunction`, just computes the integral of u(t)
        """
        theta = lambda _: 0  # Dummy initialisation
        if original_time:
            theta = PolarAngle._get_theta_original(
                timings, theta_i, theta_f, k, **kwargs
            )
        else:
            theta = PolarAngle._get_theta_rescaled(timings, theta_i, theta_f, k)
        return cls(theta, theta_i, theta_f, False)

    @staticmethod
    def _get_theta_rescaled(
        timings: tuple[float, float, float], theta_i: float, theta_f: float, k: int
    ) -> Callable[float, float]:
        PolarAngle._check_input(timings, k)
        total_duration = PolarAngle._get_total_duration(timings, k)
        slope = PolarAngle._get_slope(timings, theta_i, theta_f, k, total_duration)

        def theta(t: float) -> float:
            if t < 0.0 or t > total_duration:
                raise ValueError(
                    f"Time parameter 't' should be in [0, {total_duration}], not '{t}'."
                )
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

        return theta

    @staticmethod
    def _get_theta_original(
        timings: tuple[float, float, float],
        theta_i: float,
        theta_f: float,
        k: int,
        detuning: float,
        chirp: Callable[float, float],
    ) -> Callable[float, float]:
        theta_rescaled = PolarAngle._get_theta_rescaled(timings, theta_i, theta_f, k)
        total_duration = PolarAngle._get_total_duration(timings, k)
        slope = PolarAngle._get_slope(timings, theta_i, theta_f, k, total_duration)
        print("slope:", slope)
        t1, t2, t3 = timings
        print(timings)
        print([theta_rescaled(t1 + j * t2 + (j - 1) * t3) for j in range(1, k + 1)])

        def theta(t: float) -> float:
            # FIXME: This plots a straight line
            current_theta = theta_i
            t_original = 0.0
            t_rescaled = t1
            j = 0
            # print(current_theta)
            while current_theta >= theta_f:
                theta_resc = theta_rescaled(t_rescaled)
                theta_loc = PolarAngle._get_theta_rescaled_interval(
                    (theta_resc, current_theta),
                    current_theta,
                    t_original,
                    slope,
                    detuning,
                    chirp,
                )
                try:
                    theta_or = theta_loc(t)
                except ValueError:
                    theta_or = None
                # print(t, theta_or, theta_resc)
                if theta_or != None and theta_or >= theta_resc:
                    return theta_or
                t_original = PolarAngle._get_on_duration(
                    t_original, theta_resc, theta_loc
                )
                current_theta = theta_resc
                # print("\tt_original (bef):", t_original)
                t_original = PolarAngle._get_off_duration(
                    t2, t_original, current_theta, detuning, chirp
                )
                # print("\tt_original:", t_original)
                if t <= t_original:
                    return theta_resc
                if j == k - 1:
                    t_rescaled += t2 + t1
                else:
                    t_rescaled += t2 + t3
                # print("\tt_rescaled:", t_rescaled)
                j += 1

        return theta

    @staticmethod
    def _get_on_duration(
        t_start: float,
        theta_resc: float,
        theta_loc: Callable[float, float],
        step: float = 0.001,
    ) -> float:
        t = t_start
        th = None
        try:
            th = theta_loc(t)
        except ValueError:
            pass
        while th != None and th > theta_resc:
            t += step
            try:
                th = theta_loc(t)
            except ValueError:
                th = None
        if th == None:
            return t - step
        return t

    @staticmethod
    def _get_next_bang(
        t_i: float,
        theta_i: float,
        theta_f: float,
        hatD: Callable[float, float],
        is_on: bool = True,
    ) -> float:
        if is_on:
            return PolarAngle._get_on_duration(t_i, theta_i, theta_f, v, hatD)
        return None

    @staticmethod
    def _get_off_duration(
        t2: float,
        t_i: float,
        theta_i: float,
        detuning: float,
        chirp: Callable[float, float],
    ) -> float:
        f = (
            lambda t_f: detuning * t_f
            + chirp(t_f)
            - detuning * t_i
            - chirp(t_i)
            + t2 * np.cos(theta_i)
        )
        """
        print(t2, t_i, theta_i, detuning)
        ts = np.arange(7.4)
        ys = [f(t) for t in ts]
        plt.plot(ts, ys)
        plt.show()
        """
        # TODO: Check to '+' sign before the cos(theta) term above
        sol = sp.optimize.fsolve(f, t_i)
        for s in sorted(sol):
            if s > t_i:
                return s
        # sol = sp.optimize.brentq(f, t_i, t_i + 10)
        raise ValueError(f"tf < t_i: {sol} < {t_i}.")

    @staticmethod
    def _get_slope(
        timings: tuple[float, float, float],
        theta_i: float,
        theta_f: float,
        k: int,
        total_duration: float,
    ) -> float:
        return (theta_f - theta_i) / (total_duration - k * timings[1])

    @staticmethod
    def _get_theta_rescaled_interval(
        interval: tuple[float, float],
        theta_i: float,
        t_i: float,
        slope: float,
        detuning: float,
        chirp: Callable[float, float],
    ) -> Callable[float, float]:
        def theta(t: float) -> float:
            th = np.asin(
                np.sin(theta_i) - slope * (detuning * (t - t_i) + chirp(t) - chirp(t_i))
            )
            # TODO: Check that the '-' above is actually correct
            # TODO: Handle exceptions appropriately!
            if th >= interval[0] and th <= interval[1]:
                return th
            th = np.pi - th
            # print(th, interval)
            if th >= interval[0] and th <= interval[1]:
                return th
            # return None
            raise ValueError(
                f"Theta value '{th}' out of bounds: [{interval[0]}, {interval[1]}]"
            )

        return theta
