# compute_timings.py

from argparse import ArgumentParser
import time
import os
from api.TimingsTestCase import TimingsTestCase
from utils import prepare_timings_parser

def main():
    CWD = os.path.abspath(os.path.dirname(__file__))
    parser = prepare_timings_parser()
    args = vars(parser.parse_args())
    k = args['off_pulses']
    vmin = args['v_minimum']
    vmax = args['v_maximum']
    vstep = args['v_step']
    phase = args['phase']
    filename = args['filename'] if args['filename'] != "" else f"timings_k{k}_vmin{vmin}_vmax{vmax}_vstep{vstep}_ph{phase}.json"
    timings_path = os.path.join(CWD, args['directory'], filename)
    test = TimingsTestCase(k, vmin, vmax, vstep, phase)
    print("Running test...")
    start = time.time()
    test.run()
    end = time.time()
    test_duration = end - start
    print(f"Test run successfully in {test_duration}s.")
    test.write()
    print(f"Results written at: {test.target_path}")

if __name__ == "__main__":
    main()
