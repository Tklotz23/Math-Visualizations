import matplotlib.pyplot as plt
import numpy as np

def plot_parabola(a, b, c):
    """
    Plot a parabola defined by the quadratic equation ax^2 + bx + c = 0.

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
        The figure object.
    ax : matplotlib.axes.Axes
        The axis object.
    roots : list of float
        Real roots of the quadratic equation (empty list if discriminant < 0).
    """
    if a == 0:
        raise ValueError("Coefficient 'a' must be non-zero for a quadratic equation.")
    # Calculate discriminant
    discriminant = b**2 - 4*a*c
    # Determine real roots
    roots = []
    if discriminant >= 0:
        sqrt_disc = np.sqrt(discriminant)
        root1 = (-b + sqrt_disc) / (2*a)
        root2 = (-b - sqrt_disc) / (2*a)
        roots = [root1, root2] if discriminant > 0 else [root1]
    # Choose x range around vertex and roots (if any)
    vertex_x = -b / (2*a)
    if roots:
        x_min = min(min(roots), vertex_x) - 5
        x_max = max(max(roots), vertex_x) + 5
    else:
        x_min = vertex_x - 10
        x_max = vertex_x + 10
    x = np.linspace(x_min, x_max, 400)
    y = a*x**2 + b*x + c
    fig, ax = plt.subplots()
    ax.plot(x, y, label=f"{a}x^2 + {b}x + {c}=0")
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    # Mark real roots if they exist
    for r in roots:
        ax.plot(r, 0, 'ro')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True)
    return fig, ax, roots
