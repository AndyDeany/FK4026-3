import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


plt.style.use("dark_background")


def lu(A: np.ndarray):
    """Return an LU decomposition of A.

    Does not currently work if A has any 0 entries on its main diagonal.
    """
    if not A.shape[0] == A.shape[1]:
        raise ValueError("`A` must be a square a matrix.")

    n = A.shape[0]
    U = A.copy()
    L = np.zeros((n, n), float)
    # P = np.identity(n)

    # Gaussian elimination
    for m in range(n):
        # for i in range(m, n):
        #     if U[i, m] == 0:
        #         continue
        #
        #     U[[m, i]] = U[[i, m]]   # Swap two rows so we have a non-zero pivot element
        #     P[[m, i]] = P[[i, m]]   # Keep track of swaps
        #     break
        # else:
        #     raise ValueError(f"No non-zero element in the {m}th column. Matrix is uninvertible.")

        # Divide by the pivot element
        pivot = U[m, m]
        U[m, :] /= pivot
        L[m, m] = pivot

        # Now subtract from the lower rows
        for i in range(m+1, n):
            mult = U[i, m]
            U[i, :] -= mult * U[m, :]
            L[i, m] = mult

    return L, U


def solve(A: np.ndarray, v: np.ndarray):
    """Solve Ax=v using LU decomposition."""
    L, U = lu(A)                            # Now the problem is LUx=v
    y = solve_lower_triangular(L, v)        # Solve Ly=v
    return solve_upper_triangular(U, y)     # Solve Ux=y <=> LUx=Ly <=> Ax=v


def solve_lower_triangular(L: np.ndarray, b: np.ndarray):
    """Solve Lx=b for x, where L is a lower triangular matrix."""
    n = L.shape[0]
    x = np.empty(n, float)
    for i in range(n):
        x[i] = b[i]
        for j in range(i):
            x[i] -= L[i, j] * x[j]
        x[i] /= L[i, i]
    return x


def solve_upper_triangular(U: np.ndarray, b: np.ndarray):
    """Solve Ux=b for x, where U is an upper triangular matrix."""
    n = U.shape[0]
    x = np.empty(n, float)
    for i in range(n-1, -1, -1):
        x[i] = b[i]
        for j in range(i+1, n):
            x[i] -= U[i, j] * x[j]
        x[i] /= U[i, i]
    return x



def uppgift_1():
    """Run the code for the solutions to Uppgift 2."""
    A = np.array([[2, 1, 4, 1],
                  [3, 4, -1, -1],
                  [1, -4, 1, 5],
                  [2, -2, 1, 3]], float)
    v = np.array([-4, 3, 9, 7], float)
    L, U = lu(A)
    print("A:")
    print(A)
    print("L:")
    print(L)
    print("U:")
    print(U)
    print("LU:")
    print(L @ U)
    print("We see the LU = A.")
    print(f"Solving Ax=v with my LU decomposition gives x={solve(A, v)}.")
    print(f"np.linalg.solve gives {np.linalg.solve(A, v)}.")
    print("We see that the solutions are the same.")


def newton_raphson(f, f_prime, x0, tolerance=1e-6, max_iter=500) -> list[int]:
    """Carry out the Newton-Raphson method on the given function f with the given starting value x0.

    `f_prime` must be the derivative to f.
    `tolerance` is the required difference between subsequent values for "convergence".
    `max_iter` is the maximum amount of iterations before the algorithm is deemed non-convergent.
    """
    x = [x0]
    for _ in range(max_iter):
        h = - f(x[-1]) / f_prime(x[-1])
        x.append(x[-1] + h)
        if abs(h) < tolerance:
            return x
    raise RuntimeError("Did not converge.")


def plot(output):
    """Plot the convergence of the Newton-Raphson method."""
    root = output[-1]
    ax = plt.subplots(figsize=(8, 5))[1]
    ax.plot(output, marker="o", color="tab:green")
    ax.axhline(root, color="tab:red", linestyle="--", linewidth=1, label=f"L1 = {root:_.0f} km")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.xlabel("Iteration")
    plt.ylabel("r (km)")
    plt.title("Radius r against iterations of Newton-Raphson method")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


G = 6.674e-11       # Gravitational constant
M = 5.974e24        # Mass of the Earth
m = 7.348e22        # Mass of the Moon
R = 3.844e8         # Lunar orbital radius
omega = 2.662e-6    # Lunar orbital angular velocity

# GM/r² - Gm/(R-r)² = ω²r
# => GM(R-r)² - Gmr² = ω²r³(R-r)²
# => GMR² - 2GMRr + GMr² - Gmr² = ω²r³R² - 2ω²r⁴R + ω²r⁵
# => f(r) := ω²r⁵ - 2ω²Rr⁴ + ω²R²r³ + G(m-M)r² + 2GMRr - GMR² = 0

a0 = -G * M * R ** 2
a1 = 2 * G * M * R
a2 = G * (m - M)
a3 = omega ** 2 * R ** 2
a4 = -2 * omega ** 2 * R
a5 = omega ** 2


def uppgift_2():
    """Run the code for the solutions to Uppgift 2."""
    def f(r: float) -> float:
        """f such that f(r) = 0 is the Earth-Moon Lagrange equation."""
        return a5*r**5 + a4*r**4 + a3*r**3 + a2*r**2 + a1*r + a0

    def f_prime(r: float) -> float:
        """The derivative of the function f : f(r) = 0 is the Earth-Moon Lagrange equation."""
        return 5*a5*r**4 + 4*a4*r**3 + 3*a3*r**2 + 2*a2*r + a1

    start_guess = 1e7   # Somewhere between the Earth and the Moon
    print(f"We go with the start guess {start_guess}, as this is between the Earth and the Moon.")
    output = newton_raphson(f, f_prime, start_guess)
    output_km = np.array(output) / 1e3
    root = output[-1]
    root_km = output_km[-1]
    print(f"Root lies between the Earth and the Moon (as L1 should): {0 < root < R}")
    print(f"r_L1 = {root:_.0f} m = {root_km:_.0f} km.")
    plot(output_km)

    print(f"f(r_L1) = f({root:.0f}) = {f(root)}")
    print("So we see that r_L1 solves f(r) = 0.")


if __name__ == "__main__":
    uppgift_1()
    uppgift_2()
