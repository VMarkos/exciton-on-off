# bulk_solve.py

import os
from argparse import ArgumentParser

from utils import extended_float, load_timings
from api.BulkSolver import BulkSolver


def prepare_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-k",
        "--k",
        type=int,
        default=2,
        help="Number of 'off' pulse (used for the computation of the polar angle). Default value: 2.",
    )
    parser.add_argument(
        "-v",
        "--v",
        type=float,
        default=0.35,
        help="Maximum control amplitude (usaed for the computation of the polar angle). Default value: 0.35.",
    )
    parser.add_argument(
        "-d",
        "--detuning",
        nargs="+",
        type=float,
        default=[0.001],
        help="Detuning range or single value in ps^(-1) to be used. If a range is provided, it should be in the form [start, stop, step]. Default value: [0.001].",
    )
    parser.add_argument(
        "-R",
        "--R",
        nargs="+",
        type=float,
        default=[80],
        help="Interparticle distance in nm or range of distances. Default value: [80].",
    )
    parser.add_argument(
        "-t0",
        "--t_0",
        nargs="+",
        type=float,
        default=[11.5],
        help="Pulse half-duration value or range in ps. Default value: [11.5].",
    )
    parser.add_argument(
        "-N",
        "--N",
        nargs="+",
        type=int,
        default=[20],
        help="Number of terms to be used for the interparticle interference coefficient, G, or range of such. Default value: [20].",
    )
    parser.add_argument(
        "-T1",
        "--T_1",
        nargs="+",
        type=extended_float,
        default=[0.8e3],
        help="Spontaneous emmision time T_1 or range of such values. Default value: [0.8e3].",
    )
    parser.add_argument(
        "-T2",
        "--T_2",
        nargs="+",
        type=extended_float,
        default=[0.3e3],
        help="Dephasing time T_2 or range of such values. Default value: [0.3e3].",
    )
    return parser


def main():
    parser = prepare_parser()
    args = vars(parser.parse_args())
    k = args["k"]
    v = args["v"]
    kwargs = {a: v for a, v in args.items() if a not in ["k", "v"]}
    bsol = BulkSolver(k, v, **kwargs)
    bsol.solve()
    bsol.write()


if __name__ == "__main__":
    main()
