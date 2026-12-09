import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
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
            x4 = x3
            x3, f3 = x2, f2
            x2 = x4 - (x4-x1) / PHI
            f2 = f(x2)
        else:
            x1 = x2
            x2, f2 = x3, f3
            x3 = x1 + (x4-x1) / PHI
            f3 = f(x3)

    return 0.5*(x1+x4)


def plot(f, a, b, **kwargs):
    """Plot the given function on the interval [a, b]."""
    x = np.linspace(a, b, 100)
    plt.plot(x, f(x), **kwargs)
    plt.ylim(bottom=0)


def uppgift1():
    """Execute the code for uppgift 1."""
    print("Uppgift 1:")
    def f(x: float) -> float:
        return (np.sin(np.exp(x)))**2 + x**2

    plot(f, 0.7, 2)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.1))
    plt.grid(alpha=0.3)
    plt.title("Plot of f(x) = (sin(eˣ))² + x²")
    plt.show()

    def find_minimum(a, b):
        print(f"\nSearching for a minimum on the interval [{a}, {b}]...")
        minimum = golden_ratio_minimum_search(f, a, b)
        print(f"  Found minimum at x={minimum:.6f}, f({minimum:.6f})={f(minimum):.6f}.")
        sp_minimum = minimize(f, 0.5*(a+b), bounds=[(a, b)]).x[0]
        print(f"  Scipy gives x={sp_minimum:.6f}, f({sp_minimum:.6f})={f(sp_minimum):.6f}.")
        print(f"  My function and scipy agree: {np.isclose(minimum, sp_minimum, atol=1e-4)}.")

    find_minimum(0.8, 1.2)
    find_minimum(1.7, 1.9)


def uppgift2():
    """Execute the code for uppgift 2."""
    print("Uppgift 2:\n")
    t = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])
    f = np.array([50, 33, 31, 14, 20, 13])
    n = np.log(f)
    # n(t) = log(f)
    # => ∂n/∂f = 1/f
    # => σ²_n = |∂n/∂f|² * σ²_f
    # => σ_n = |∂n/∂f| * σ_f
    # => σ_n = (1/f) * sqrt(f) = 1/sqrt(f)      (nb: f>=0 => |1/f| = 1/f)
    sigma_n = 1 / np.sqrt(f)

    print("1)")
    for i in range(len(t)):
        print(f"t = {t[i]} s, n = {n[i]:.4f}, σ_n = {sigma_n[i]:.4f}")

    M = np.array([[1]*len(t), t], dtype=float).T
    print("\n2) M: (row M_i = [1, t_i])")
    print(M)

    c = np.linalg.inv(M.T @ M) @ M.T @ n
    print(f"\n3) Using Mc = n we get c = {c} with MKM.")
    print(f"This gives A = exp(c_0) = {np.exp(c[0]):.4f}, λ = -c_1 = {-c[1]:.4f} s⁻¹.")

    print(f"\n4) Condition number κ(MᵀM) = {np.linalg.cond(M.T @ M):.4f}.")

    sigma_c_squared = np.linalg.inv(M.T @ M) * np.mean(sigma_n)**2
    print("\n5) σ²_c:")
    print(sigma_c_squared)

    sigma_l = np.sqrt(sigma_c_squared[1, 1])
    print(f"\n6) σ_λ = {sigma_l:.4f} s⁻¹.")

    sign = "+" if c[1] >= 0 else "-"
    plot(lambda x: c[0] + c[1]*x, 0, 3, label=f"n(t) = {c[0]:.4f} {sign} {abs(c[1]):.4f}t")
    plt.errorbar(t, n, yerr=sigma_n, fmt="o", color="tab:red", capsize=3, zorder=10)
    plt.ylim(top=5)
    plt.xlabel("time t (s)")
    plt.ylabel("n(t)")
    plt.title("Estimated plot of n(t) = log(f(t)) = log(A) - λt against time (t)")
    plt.legend()
    plt.show()
    print("\n7) The estimation seems pretty good, "
          "just one data point misses the line with its error bar.")


if __name__ == "__main__":
    print("")
    uppgift1()
    print("\n----------------------------------------\n")
    uppgift2()
