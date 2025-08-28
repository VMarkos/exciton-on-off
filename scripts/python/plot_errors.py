# plot_errors.py

import os
from api.LogErrorPlotter import LogErrorPlotter
from argparse import ArgumentParser


def prepare_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-d",
        "--directory",
        type=str,
        default="results",
        help="Directory in whihc to look for log files (Default: 'results').",
    )
    parser.add_argument(
        "-f",
        "--filename",
        type=str,
        default="",
        help="Path to log files from which to read (Default: '').",
    )
    return parser


def main():
    parser = prepare_parser()
    args = vars(parser.parse_args())
    CWD = os.path.abspath(os.path.dirname(__file__))
    directory = args["directory"]
    filename = args["filename"]
    path = os.path.join(CWD, directory, filename)
    print("Loading data...")
    p = LogErrorPlotter(path)
    print("Gnerating plot...")
    p.generate_plot()
    p.save(filename[:-3].replace("timings", "errors") + ".pdf")
    print(f"Figure saved at: {p.save_path}")


if __name__ == "__main__":
    main()
