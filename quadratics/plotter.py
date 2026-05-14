import numpy as np
import matplotlib.pyplot as plt


def plot_parabola(a, b, c):
    """Plot the parabola y = ax^2 + bx + c and mark its real roots.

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
        The axes object of the plot.
    roots : list of float
        A list of the real roots of ax^2 + bx + c = 0.
        Empty if the discriminant is negative, contains one element
        if the discriminant is zero, and two elements otherwise.
    """
    discriminant = b ** 2 - 4 * a * c

    if discriminant >= 0:
        root1 = (-b + np.sqrt(discriminant)) / (2 * a)
        root2 = (-b - np.sqrt(discriminant)) / (2 * a)
        if discriminant == 0:
            roots = [root1]
        else:
            roots = [root1, root2]
    else:
        roots = []

    x = np.linspace(-10, 10, 400)
    y = a * x ** 2 + b * x + c

    fig, ax = plt.subplots()
    ax.plot(x, y, label=f"$y = {a}x^2 + {b}x + {c}$")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    if roots:
        ax.scatter(roots, [0] * len(roots), color="red", zorder=5, label="Real roots")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Parabola: $y = {a}x^2 + {b}x + {c}$")
    ax.legend()

    return fig, ax, roots
