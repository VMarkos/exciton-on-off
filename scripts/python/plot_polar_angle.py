# plot_polar_angle.py

import os
import glob
import json
import numpy as np

from api.PolarAngle import PolarAngle


def load_timings(path) -> dict:
    with open(path, "r") as file:
        timings = {float(k[:5]): v for k, v in json.load(file).items()}
    return timings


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
    detuning = 10.0
    chirp = lambda _: 0.0
    hbar = 6.582119569e-16
    mks_v = v * hbar
    theta = PolarAngle(timings[:3], k, v, timings[3], theta_i, theta_f, detuning, chirp)
    theta.plot(normalize_t=True)


if __name__ == "__main__":
    main()
