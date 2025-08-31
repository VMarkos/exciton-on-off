# utils.py

import json
import os
import numpy as np
from argparse import ArgumentParser, ArgumentTypeError


def _init_d_plot_kwargs() -> tuple[dict, dict]:
    detuning = 0.01
    chirp = lambda _: 0.0
    int_chirp = lambda _: 0.0
    theta_f = np.atan(0.1)
    theta_i = np.pi - theta_f
    theta_kwargs = {
        "detuning": detuning,
        "chirp": int_chirp,
        "theta_i": theta_i,
        "theta_f": theta_f,
    }
    solver_kwargs = {
        "detuning": detuning,
        "chirp": chirp,
        "T_1": 0.8e3,
        "T_2": 0.3e3,
        "N": 20,
        "R": 80,
        "t_0": 11.5,
        "t_p": 11.5,
    }
    return theta_kwargs, solver_kwargs


def extended_float(x):
    if x == "inf":
        return np.inf
    if x == "-inf":
        return -np.inf
    try:
        x = float(x)
    except ValueError:
        raise ArgumentTypeError(f"{x} is not a floating point literal!")
    return x


def load_timings(path) -> dict:
    with open(path, "r") as file:
        timings = {float(k[:5]): v for k, v in json.load(file).items()}
    return timings


def prepare_timings_parser() -> ArgumentParser:
    """Terminal argument parser for timings-related scripts."""
    parser = ArgumentParser()
    parser.add_argument(
        "-k",
        "--off-pulses",
        type=int,
        default=2,
        help="Number of 'off' pulses for the control function u. Default value: 2",
    )
    parser.add_argument(
        "-vmin",
        "--v-minimum",
        type=float,
        default=0.1,
        help="Minimum value of v (max control pulse magnitude). Default value: 0.1",
    )
    parser.add_argument(
        "-vmax",
        "--v-maximum",
        type=float,
        default=1.2,
        help="Maximum value of v (max control pulse magnitude). Default value: 1.2.",
    )
    parser.add_argument(
        "-vstep",
        "--v-step",
        type=float,
        default=0.05,
        help="v step between vmin and vmax. The range generated is equivalent to the output of numpy's np.arange(vmin, vmax, vstep). Default value: 0.05.",
    )
    parser.add_argument(
        "-ph",
        "--phase",
        type=float,
        default=0.00,
        help="Complex Rabi frequency time independent phase as a multiply of pi radians. So `ph=0.75` is interpreted as 0.75pi == 3pi/4. Default value: 0.00.",
    )
    parser.add_argument(
        "-d",
        "--directory",
        type=str,
        default="results",
        help="Directory where timings reside. Default value: 'results'.",
    )
    parser.add_argument(
        "-f",
        "--filename",
        type=str,
        default="",
        help="Filename for reading / writing timings. Default value: '' (empty string). If not provided, the target script filename is generate by using the values of all other arguments in the following way:'DIRECTORY/timings_vminV_MIN_vmaxV_MAX_vstepV_STEP.json'. **REMARK**: The name generation process is identical between timings computing and plotting scripts thus, there is no need to use this attribute other than using entirely custom naming conventions.",
    )
    parser.add_argument(
        "-t3min",
        "--t3min",
        type=float,
        default=0.01,
        help="Minimum t3 value for the numerical approximation of the solution of |a_x + I * a_y| == 0, as a multiple of pi (Default: 0.01).",
    )
    return parser


def json_to_csv(json_file_path, round_v: int = 4) -> None:
    """Export JSON timings data to CSV, assuming a flat (non-nested) JSON structure"""
    dirname, filename = os.path.split(json_file_path)
    with open(json_file_path, "r") as json_file:
        json_data = json.load(json_file)
    csv_lines = "\n".join(
        ", ".join([str(round(float(v), round_v))] + [str(t) for t in times])
        for v, times in json_data.items()
    )
    CSV_PATH = os.path.join(dirname, filename[:-4] + "csv")
    with open(CSV_PATH, "w") as csv_file:
        csv_file.writelines(csv_lines)


class Interval:
    def __init__(
        self, left: float, right: float, tol: float = 0.0, fix_order: bool = True
    ) -> None:
        if left > right:
            if not fix_order:
                raise ValueError(f"Left / right misalignment: '{left} > {right}'.")
            left, right = right, left
        self.left = left
        self.right = right
        self._tol = tol

    def __contains__(self, x: float) -> bool:
        return x >= self.left - self._tol and x <= self.right + self._tol

    def __iter__(self) -> iter:
        return iter((self.left, self.right))

    def clamp(self, x: float) -> float:
        if x in self:
            return x
        if self.is_left_of(x):
            return self.right
        return self.left

    def is_right_of(self, x: float) -> bool:
        return x < self.left

    def is_left_of(self, x: float) -> bool:
        return x > self.right

    def __str__(self) -> str:
        return f"[{self.left}, {self.right}]"
