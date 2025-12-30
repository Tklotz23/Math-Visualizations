"""
Plot a quadratic function (parabola) and visualize its real roots.
"""
import numpy as np
import matplotlib.pyplot as plt

def plot_parabola(a, b, c, x_range=(-10, 10), num_points=1000):
    """
    Plot the parabola y = a*x**2 + b*x + c and mark its real roots.

    Parameters
    ----------
    a, b, c : float
        Coefficients of the quadratic polynomial.
    x_range : tuple (xmin, xmax)
        Domain over which to plot the curve.
    num_points : int
        Number of sample points for the plot.

    Returns
    -------
    fig, ax : matplotlib figure and axis objects.
    """
    # Generate x values
    x = np.linspace(x_range[0], x_range[1], num_points)
    y = a * x**2 + b * x + c

    # Create plot
    fig, ax = plt.subplots()
    ax.plot(x, y, 'b-', linewidth=2, label=f'$y = {a}x^2 + {b}x + {c}$')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Parabola with Real Roots')

    # Compute discriminant
    discriminant = b**2 - 4 * a * c

    roots = []
    if discriminant > 0:
        # Two distinct real roots
        root1 = (-b + np.sqrt(discriminant)) / (2 * a)
        root2 = (-b - np.sqrt(discriminant)) / (2 * a)
        roots = [root1, root2]
        ax.plot([root1, root2], [0, 0], 'ro', markersize=8, label=f'Real roots: {root1:.2f}, {root2:.2f}')
    elif discriminant == 0:
        # One real root (double)
        root = -b / (2 * a)
        roots = [root]
        ax.plot([root], [0], 'ro', markersize=8, label=f'Double root: {root:.2f}')
    else:
        # No real roots
        ax.set_title('Parabola with No Real Roots')

    ax.legend(loc='best')
    fig.tight_layout()
    return fig, ax, roots

if __name__ == '__main__':
    # Example usage
    a, b, c = 1, -3, 2   # Roots at x=1 and x=2
    fig, ax, roots = plot_parabola(a, b, c)
    plt.show()
    print(f'Roots: {roots}')