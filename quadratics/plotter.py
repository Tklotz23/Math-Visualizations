import numpy as np
import matplotlib.pyplot as plt


def plot_parabola(a, b, c):
    """Plot the parabola defined by ax^2 + bx + c and mark its real roots.

    Parameters
    ----------
    a, b, c : float
        Coefficients of the quadratic equation ax^2 + bx + c = 0.

    Returns
    -------
    tuple
        (fig, ax, roots) where `fig` is the matplotlib figure object,
        `ax` is the axis, and `roots` is a list of real roots (empty if none).
    """
    # Calculate discriminant
    discriminant = b**2 - 4*a*c
    # Determine x range based on vertex
    if a != 0:
        vertex_x = -b / (2 * a)
    else:
        vertex_x = 0
    width = 10  # choose a reasonable width around the vertex
    x = np.linspace(vertex_x - width, vertex_x + width, 400)
    y = a * x**2 + b * x + c
    fig, ax = plt.subplots()
    ax.plot(x, y, label=f"${a}x^2 + {b}x + {c}$")
    ax.axhline(0, color='black', linewidth=0.5)
    roots = []
    if discriminant >= 0:
        # Real roots exist
        if a != 0:
            sqrt_disc = np.sqrt(discriminant)
            root1 = (-b + sqrt_disc) / (2 * a)
            root2 = (-b - sqrt_disc) / (2 * a)
            if discriminant == 0:
                roots = [root1]
            else:
                roots = [root1, root2]
        else:
            # Linear equation bx + c = 0
            if b != 0:
                root = -c / b
                roots = [root]
        # Mark roots on plot
        for r in roots:
            ax.plot(r, 0, 'ro')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    return fig, ax, roots
