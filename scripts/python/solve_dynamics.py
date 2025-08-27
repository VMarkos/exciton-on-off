# solve_dynamics.py

import os
import glob
import json
import numpy as np

from api.DynamicsSolver import DynamicsSolver
from api.PolarAngle import PolarAngle

def load_timings(path) -> dict:
    with open(path, 'r') as file:
        timings = { float(k[:5]): v for k, v in json.load(file).items() }
    return timings

def main():
    CWD = os.path.abspath(os.path.dirname(__file__))
    RESULTS_DIR = os.path.join(CWD, "results")
    v = 0.15
    k = 4 
    timings_files = glob.glob(os.path.join(RESULTS_DIR, f"timings_k{k}_*.json"))
    timings_file = timings_files[0]
    theta_i = np.pi - np.atan(0.1)
    theta_f = np.atan(0.1)
    all_timings = load_timings(os.path.join(RESULTS_DIR, timings_file))
    timings = all_timings[v]
    detuning = 1
    chirp = lambda _: 0.0
    theta = PolarAngle(timings[:3], k, v, timings[3], theta_i, theta_f, detuning, chirp)
    # theta = PolarAngle.from_timings(timings[:3], theta_i, theta_f, k, detuning=detuning, chirp=chirp)
    solver = DynamicsSolver(theta, detuning=detuning) # everything else is default
    total_duration = timings[3]
    # total_duration = 2 * np.pi
    # total_duration = 47 
    t_span = (0.0, total_duration)
    samples = 200
    # solver.solve(t_span, t_eval=np.linspace(0, total_duration, samples))
    # solver.write(os.path.join(RESULTS_DIR, "test_sol.json"))
    solver.plot(t_span)

if __name__ == "__main__":
    main()
