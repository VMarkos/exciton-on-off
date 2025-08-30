# bulk_plot.py

import os

from api.BulkPlotter import BulkPlotter

def main():
    fname = "bulk_sol_k2_v0.35_d[0.001]_T_1[800.0]_T_2[300.0]_N[20]_R[10.0, 20.5, 0.5]_t_0[0.7, 12.05, 0.05].json"
    CWD = os.path.abspath(os.path.dirname(__file__))
    RESULTS_DIR = os.path.join(CWD, 'results')
    bulk_path = os.path.join(RESULTS_DIR, fname)
    x = "R"
    y = "t_0"
    z = lambda b: b['delta'][-1]
    plotter = BulkPlotter(bulk_path)
    plotter.plot(x, y, z)

if __name__ == "__main__":
    main()
