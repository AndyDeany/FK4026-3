from math import exp, sqrt, sin

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.optimize import minimize


plt.style.use("dark_background")


PHI = (1 + np.sqrt(5)) / 2     # Golden ratio




def golden_ratio_minimum_search(f, a: float, b: float, accuracy: float = 1e-6) -> float:
    """Find a minimum of f on the interval [a, b], to within the given accuracy."""
    x1 = a
    x4 = b
    x2 = x4 - (x4-x1) / PHI
    x3 = x1 + (x4-x1) / PHI
    f2 = f(x2)
    f3 = f(x3)

    while x4 - x1 > accuracy:
        if f2 < f3:
            x4, f4 = x3, f3
            x3, f3 = x2, f2
            x2 = x4 - (x4-x1) / PHI
            f2 = f(x2)
        else:
            x1,f1 = x2,f2
            x2,f2 = x3,f3
            x3 = x1 + (x4-x1) / PHI
            f3 = f(x3)

    return 0.5*(x1+x4)


def plot(f, a, b):
    """Plot the given function on the interval [a, b]."""
    x = np.linspace(a, b, 100)
    plt.plot(x, f(x))
    plt.show()


def uppgift1():
    """Execute the code for uppgift 1."""
    print("Uppgift 1:")
    def f(x: float) -> float:
        return (np.sin(np.exp(x)))**2 + x**2

    plot(f, 0.7, 2)

    min1 = golden_ratio_minimum_search(f, 0.7, 1.5, accuracy=1e-6)
    print(f"\nFirst minima at x={min1:.6f}, f({min1:.6f})={f(min1):.6f}")
    sp_min1 = minimize(f, 1.0).x[0]
    print(f"[Scipy gives x={sp_min1:6f}, f({sp_min1:.6f})={f(sp_min1):.6f}]")

    min2 = golden_ratio_minimum_search(f, 1.5, 2.0, accuracy = 1e-6)
    print(f"\nSecond minima at x={min2:.6f}, f({min2:.6f})={f(min2):.6f}")
    sp_min2 = minimize(f, 1.7).x[0]
    print(f"[Scipy gives x={sp_min2:6f}, f({sp_min2:6f})={f(sp_min2):.6f}]")

    print("My function and scipy seem to agree!")


if __name__ == "__main__":
    uppgift1()
