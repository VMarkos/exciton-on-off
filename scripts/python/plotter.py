# plotter.py

from matplotlib import pyplot as plt
import numpy as np


def plot_total_durations() -> None:
    fig, ax = plt.subplots()
    xs = np.arange(0.0, 2.0, 0.00001)
    hbar = 1.05457182 * pow(10, -34)
    theta_i = np.pi - np.arctan(0.1)
    theta_f = np.arctan(0.1)
    tau1 = lambda v: (theta_i - theta_f) / (2 * v)
    omega = lambda v: np.sqrt(v * v + 1 / hbar)
    tau2 = lambda v: 2 * hbar / np.arctan(1 / omega(v) * np.tan(omega(v) * tau1(v) / 2))
    plt.plot(xs, tau1(xs))
    plt.plot(xs, tau2(xs))
    plt.show()


def main():
    plot_total_durations()


if __name__ == "__main__":
    main()
