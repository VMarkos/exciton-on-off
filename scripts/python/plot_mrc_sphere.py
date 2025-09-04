# plot_mrc_sphere.py

import numpy as np
from matplotlib import pyplot as plt

def plot_sphere():
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # Make data
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = 10 * np.outer(np.cos(u), np.sin(v))
    y = 10 * np.outer(np.sin(u), np.sin(v))
    z = 10 * np.outer(np.ones(np.size(u)), np.cos(v))

    # Plot the sphere
    ax.plot_surface(x, y, z, alpha=1.0)

    # Plot the plane
    xs, zs = np.meshgrid(range(-12, 12), range(-12, 12))
    ys = [-2.0] * 24
    ax.plot_surface(xs, ys, zs, alpha=0.2)

    # Set an equal aspect ratio
    ax.set_aspect('equal')

    plt.show()

def main():
    plot_sphere()

if __name__ == "__main__":
    main()
