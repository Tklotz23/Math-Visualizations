import numpy as np
import matplotlib.pyplot as plt


def plot_parabola(a, b, c):
    """Plot the parabola defined by ax^2 + bx + c and mark its real roots.

    Parameters
    ----------
    a : float
        Coefficient of x^2.
    b : float
        Coefficient of x.
    c : float
        Constant term.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object containing the plot.
    ax : matplotlib.axes.Axes
        The axes object containing the plot.
    roots : list of float
        A list of real roots (empty if discriminant is negative).
    """
    discriminant = b ** 2 - 4 * a * c

    roots = []
    if discriminant >= 0:
        sqrt_disc = np.sqrt(discriminant)
        root1 = (-b + sqrt_disc) / (2 * a)
        root2 = (-b - sqrt_disc) / (2 * a)
        if discriminant == 0:
            roots = [root1]
        else:
            roots = [root1, root2]

    x = np.linspace(-10, 10, 1000)
    y = a * x ** 2 + b * x + c

    fig, ax = plt.subplots()
    ax.plot(x, y, label=f"${a}x^2 + {b}x + {c}$")
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    if roots:
        for root in roots:
            ax.plot(root, 0, "ro", markersize=8)
        ax.legend()

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Parabola: {a}x² + {b}x + {c}")

    return fig, ax, roots
