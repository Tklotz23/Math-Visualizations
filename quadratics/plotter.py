
def plot_parabola(a, b, c):
    """
    Plot the parabola defined by ax^2 + bx + c = 0.
    Marks real roots (if any) with red dots.
    Returns (fig, ax, roots) where roots is a list of real roots.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Compute vertex for appropriate x-range
    if a != 0:
        vertex_x = -b / (2 * a)
    else:
        vertex_x = 0

    x = np.linspace(vertex_x - 10, vertex_x + 10, 400)
    y = a * x ** 2 + b * x + c

    fig, ax = plt.subplots()
    ax.plot(x, y, label=f'{a}x^2 + {b}x + {c}')
    ax.axhline(0, color='black', linewidth=0.5)

    discriminant = b ** 2 - 4 * a * c
    roots = []
    if discriminant >= 0 and a != 0:
        sqrt_disc = np.sqrt(discriminant)
        root1 = (-b + sqrt_disc) / (2 * a)
        root2 = (-b - sqrt_disc) / (2 * a)
        if discriminant == 0:
            roots = [root1]
        else:
            roots = [root1, root2]
        for r in roots:
            ax.plot(r, 0, 'ro')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True)
    return fig, ax, roots

