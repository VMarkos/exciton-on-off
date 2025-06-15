# plot_timings.py

import os
from argparse import ArgumentParser
from api.TimingsPlotter import TimingsPlotter
from utils import prepare_timings_parser

def main():
    CWD = os.path.abspath(os.path.dirname(__file__))
    parser = prepare_timings_parser()
    args = vars(parser.parse_args())
    filename = args['filename'] if args['filename'] != "" else f"timings_k{args['off_pulses']}_vmin{args['v_minimum']}_vmax{args['v_maximum']}_vstep{args['v_step']}.json"
    timings_path = os.path.join(CWD, args['directory'], filename)
    p = TimingsPlotter(timings_path, args['off_pulses'])
    p.generate_plot()
    p.save(filename[:-4] + "pdf")

if __name__ == "__main__":
    main()
