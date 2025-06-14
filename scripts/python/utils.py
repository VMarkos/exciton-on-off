# utils.py

from argparse import ArgumentParser

def prepare_timings_parser() -> ArgumentParser: 
    """ Terminal argument parser for timings-related scripts. """
    parser = ArgumentParser()
    parser.add_argument("-k", "--off-pulses", type=int, default=2, help="Number of 'off' pulses.")
    parser.add_argument("-vmin", "--v-minimum", type=float, default=0.2, help="Minimum value of v (max pulse magnitude).")
    parser.add_argument("-vmax", "--v-maximum", type=float, default=1.2, help="Maximum value of v (max pulse magnitude).")
    parser.add_argument("-vstep", "--v-step", type=float, default=0.05, help="v step between vmin and vmax.")
    parser.add_argument("-d", "--directory", type=str, default="results", help="Directory where timings reside.")
    parser.add_argument("-f", "--filename", type=str, default="", help="Script to read timings from.")
    return parser
