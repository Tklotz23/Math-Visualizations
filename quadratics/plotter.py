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
        The matplotlib figure object.
    ax : matplotlib.axes.Axes
        The matplotlib axes object.
    roots : list of float
        A list containing the real roots of the quadratic equation.
        Empty if the discriminant is negative.
    """
    discriminant = b ** 2 - 4 * a * c

    if a != 0:
        vertex_x = -b / (2 * a)
    else:
        vertex_x = 0

    x_min = vertex_x - 10
    x_max = vertex_x + 10

    x = np.linspace(x_min, x_max, 500)
    y = a * x ** 2 + b * x + c

    fig, ax = plt.subplots()
    ax.plot(x, y, label=f"y = {a}x² + {b}x + {c}")
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    roots = []
    if discriminant >= 0 and a != 0:
        sqrt_disc = np.sqrt(discriminant)
        root1 = (-b + sqrt_disc) / (2 * a)
        root2 = (-b - sqrt_disc) / (2 * a)
        roots = sorted(set([root1, root2]))
        ax.scatter(roots, [0] * len(roots), color="red", zorder=5, label="Real roots")
    elif discriminant == 0 and a == 0 and b != 0:
        root = -c / b
        roots = [root]
        ax.scatter(roots, [0] * len(roots), color="red", zorder=5, label="Real root")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Parabola: y = {a}x² + {b}x + {c}")
    ax.legend()
    ax.grid(True)

    return fig, ax, roots
