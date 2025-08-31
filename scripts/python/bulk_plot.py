# bulk_plot.py

import os
from argparse import ArgumentParser

from api.BulkPlotter import BulkPlotter


def prepare_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-f",
        "--filename",
        type=str,
        default="bulk_sol_k2_v0.35_d[0.001]_T_1[800.0]_T_2[300.0]_N[20]_R[10.0, 20.5, 0.5]_t_0[0.7, 12.05, 0.05].json",
        help="Bulk results file corresponding to the data to be plotted. Default value: 'bulk_sol_k2_v0.35_d[0.001]_T_1[800.0]_T_2[300.0]_N[20]_R[10.0, 20.5, 0.5]_t_0[0.7, 12.05, 0.05].json'.",
    )
    parser.add_argument(
        "-ds",
        "--dimensions",
        nargs=2,
        type=str,
        default=["t_0", "R"],
        help="Dimensions for the 'x' and 'y' axes of the bulk plot. Default value: ['t_0', 'R'].",
    )
    parser.add_argument(
        "-us",
        "--units",
        nargs=2,
        type=str,
        default=["ps", "nm"],
        help="Units to be used for the x and y dimensions - utilised in axes labels. Default value: ['ps', 'nm'].",
    )
    return parser


def main():
    parser = prepare_parser()
    args = vars(parser.parse_args())
    fname = args["filename"]
    x, y = args["dimensions"]
    CWD = os.path.abspath(os.path.dirname(__file__))
    RESULTS_DIR = os.path.join(CWD, "results")
    bulk_path = os.path.join(RESULTS_DIR, fname)
    z = lambda b: b["delta"][-1]
    plotter = BulkPlotter(bulk_path, args["units"])
    plotter.plot(x, y, z)


if __name__ == "__main__":
    main()
