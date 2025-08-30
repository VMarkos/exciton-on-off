# plot_dynamics.py

import numpy as np
from argparse import ArgumentParser

from api.DynamicsPlotter import DynamicsPlotter
from utils import extended_float

def _init() -> tuple[dict, dict]:
    detuning = 0.01
    chirp = lambda _: 0.0
    int_chirp = lambda _: 0.0
    theta_f = np.atan(0.1)
    theta_i = np.pi - theta_f
    theta_kwargs = {
        'detuning': detuning,
        'chirp': int_chirp,
        'theta_i': theta_i,
        'theta_f': theta_f,
    }
    solver_kwargs = {
        'detuning': detuning,
        'chirp': chirp,
        'T_1': 0.8e3,
        'T_2': 0.3e3,
        'N': 20,
        'R': 80,
        't_0': 11.5,
        't_p': 11.5,
    }
    return theta_kwargs, solver_kwargs

def _get_kvs(ks: list[int]) -> dict[int, list[float]]:
    KVS = {
        1: [1.000, 0.800, 0.600],
        2: [0.450, 0.300, 0.250],
        3: [0.220, 0.200, 0.180],
        4: [0.151, 0.145, 0.139],
        5: [0.115, 0.110, 0.105],
        # k values that are not significant in our case
        # 6: [],
        # 7: [],
        # 8: [],
    }
    return { k: KVS[k] for k in ks }

def prepare_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-ks",
        "--ks",
        type=int,
        nargs="*",
        default=[1, 2, 3, 4, 5],
        help="List of k values to plot (values of v are hardcoded for now). Default value: [1, 2, 3, 4, 5].",
    )
    parser.add_argument(
        "-R",
        "--R",
        type=float,
        default=80,
        help="Interparticle distance, R, between the SQD and the MNP in nm. Default value: 80 nm."
    )
    parser.add_argument(
        "-T1",
        "--T_1",
        type=extended_float,
        default=0.8e3,
        help="Spontaneous emmission time for a two level system. Default value: 0.8 ns.",
    )
    parser.add_argument(
        "-T2",
        "--T_2",
        type=extended_float,
        default=0.3e3,
        help="Dephasing time for a two level system. Default value: 0.3 ns.",
    )
    parser.add_argument(
        "-t0",
        "--t_0",
        type=float,
        default=11.5,
        help="Half pulse duration in ps. Default value: 11.5 ps.",
    )
    parser.add_argument(
        "-tp",
        "--t_p",
        type=float,
        default=11.5,
        help="Pulse width in ps. Irrelevant for studied optimal pulses, in which case it should be equal to t_0 but useful for the parametrisation of generic envelopes, e.g., Gaussian, sech etc. Default value: 11.5 ps.",
    )
    parser.add_argument(
        "-d",
        "--detuning",
        type=float,
        default=0.01,
        help="Detuning of the external field with the SQD-MNP system in ps^(-1). Default value: 0.01",
    )
    return parser

def main():
    parser = prepare_parser()
    args = vars(parser.parse_args())
    ks = args["ks"]
    s_args = { a: v for a, v in args.items() if a != 'ks' }
    kvs = _get_kvs(ks)
    theta_kwargs, solver_kwargs = _init()
    solver_kwargs.update(s_args)
    plotter = DynamicsPlotter(kvs, theta_kwargs, solver_kwargs)
    plotter.plot_dynamics()

if __name__ == "__main__":
    main()
