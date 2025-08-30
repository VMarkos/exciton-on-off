# plot_timings.py

import os
from argparse import ArgumentParser
from api.TimingsPlotter import TimingsPlotter, MinTimingsPlotter, BulkMinTimingsPlotter
from utils import prepare_timings_parser


def init_parser() -> ArgumentParser:
    parser = prepare_timings_parser()
    parser.add_argument(
        "-ks",
        "--ks",
        type=int,
        nargs="*",
        default=[],
        help="Values of 'k' to be used to compute minimum timings. Default value: [].",
    )
    parser.add_argument(
        "-fs",
        "--filenames",
        type=str,
        nargs="*",
        default=[],
        help="Filenames corresponding to timing results to be used as data sources. Default: [].",
    )
    parser.add_argument(
        "-phs",
        "--phases",
        type=float,
        nargs="*",
        default=[],
        help="Phases to plot bulk min timings. Default: [].",
    )
    return parser


def main():
    CWD = os.path.abspath(os.path.dirname(__file__))
    parser = init_parser()
    args = vars(parser.parse_args())
    tp = None
    filename = ""
    timings_path = ""
    target_fname = ""
    if args["ks"] and args["phases"]:
        p = BulkMinTimingsPlotter(args["ks"], args["phases"])
        target_fname = f"bulk_timings_plot_k{'-'.join(map(str, args['ks']))}_ph{'-'.join(map(str, args['phases']))}.pdf"
    elif args["ks"]:
        tp = MinTimingsPlotter
        filename = (
            args["filename"]
            if args["filename"] != ""
            else f"min_timings_k{'-'.join(map(str, args['ks']))}_ph{args['phase']}_t3min{args['t3min']}.json"
        )
        timings_path = map(
            lambda f: os.path.join(CWD, args["directory"], f), args["filenames"]
        )
        p = tp(timings_path, args["ks"])
        target_fname = f"min_timings_k{'-'.join(map(str, args['ks']))}_ph{args['phase']}_t3min{args['t3min']}.pdf"
    else:
        tp = TimingsPlotter
        filename = (
            args["filename"]
            if args["filename"] != ""
            else f"timings_k{args['off_pulses']}_vmin{args['v_minimum']}_vmax{args['v_maximum']}_vstep{args['v_step']}_ph{args['phase']}_t3min{args['t3min']}.json"
        )
        timings_path = os.path.join(CWD, args["directory"], filename)
        p = tp(timings_path, args["off_pulses"], args["v_minimum"], args["v_maximum"])
        target_fname = f"timings_k{args['off_pulses']}_vmin{args['v_minimum']}_vmax{args['v_maximum']}_vstep{args['v_step']}_ph{args['phase']}_t3min{args['t3min']}.pdf"
    p.generate_plot()
    p.save(target_fname)
    print(f"Figure saved at: {p.save_path}")


if __name__ == "__main__":
    main()
