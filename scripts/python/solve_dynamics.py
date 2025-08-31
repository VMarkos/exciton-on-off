# solve_dynamics.py

import os
import glob
import json
import numpy as np

from typing import Callable
from argparse import ArgumentParser

from utils import load_timings
from api.DynamicsSolver import DynamicsSolver
from api.PolarAngle import PolarAngle


def prepare_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-d",
        "--detuning",
        type=float,
        default=0.001,
        help="Detuning value in ps^(-1). Default value: 0.001 ps^(-1)",
    )
    parser.add_argument(
        "-R",
        "--R",
        type=float,
        default=80,
        help="Interparticle distance in nm. Default value: 80 nm.",
    )
    parser.add_argument(
        "-t0",
        "--t_0",
        type=float,
        default=11.5,
        help="Pulse duration in ps. Default value: 11.5 ps",
    )
    return parser


def main():
    CWD = os.path.abspath(os.path.dirname(__file__))
    RESULTS_DIR = os.path.join(CWD, "results")
    v = 0.35
    k = 2
    timings_files = glob.glob(os.path.join(RESULTS_DIR, f"timings_k{k}_*.json"))
    timings_file = timings_files[0]
    theta_i = np.pi - np.atan(0.1)
    theta_f = np.atan(0.1)
    all_timings = load_timings(os.path.join(RESULTS_DIR, timings_file))
    timings = all_timings[v]
    parser = prepare_parser()
    args = vars(parser.parse_args())
    detuning = args["detuning"]
    # chirp = lambda t: -2.4 * (t - 11.5)
    # int_chirp = lambda t: -1.2 * (t - 11.5) ** 2
    chirp = lambda _: 0.0
    int_chirp = lambda _: 0.0
    # theta = lambda _: 0.0
    theta = PolarAngle(
        timings[:3], k, v, timings[3], theta_i, theta_f, detuning, int_chirp
    )
    # envelope = lambda t: 1.0 / np.cosh((t - 11.5) / 1.5)
    solver = DynamicsSolver(
        theta=theta,
        # envelope=envelope,
        detuning=detuning,
        T_1=0.8e3,
        T_2=0.3e3,
        R=args["R"],
        t_0=args["t_0"],
        t_p=args["t_0"],
    )  # everything else is default
    total_duration = 2 * solver.t_0
    t_span = (0.0, total_duration)
    samples = 200
    # f_int = solver._integrate_envelope()
    # print(f_int)
    # solver._plot_envelope()
    solver.solve(t_span, t_eval=np.linspace(0, total_duration, samples))
    # solver.write(os.path.join(RESULTS_DIR, "test_sol.json"))
    solver.plot(t_span)


if __name__ == "__main__":
    main()
