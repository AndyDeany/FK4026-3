import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


plt.style.use({
    "figure.facecolor": "#1A1A1A",
    "figure.edgecolor": "#1A1A1A",
    "axes.facecolor": "#1A1A1A",
    "axes.edgecolor": "#9A9A9A",
    "axes.labelcolor": "#E6E6E6",
    "text.color": "#E6E6E6",
    "xtick.color": "#9A9A9A",
    "ytick.color": "#9A9A9A",
    "xtick.labelcolor": "#E6E6E6",
    "ytick.labelcolor": "#E6E6E6",
    "grid.color": "#3A3A3A",
    "lines.color": "#E6E6E6",
    "patch.edgecolor": "#E6E6E6",
    "legend.facecolor": "#242424",
    "legend.edgecolor": "#5A5A5A",
    "savefig.facecolor": "#1A1A1A",
    "axes.prop_cycle": plt.cycler(color=[
        "deepskyblue", "tab:orange", "tab:green", "tab:purple", "goldenrod",
    ]),
})
plt.rcParams["figure.dpi"] = 200


G = 6.6738e-11      # m³·kg⁻¹·s⁻² (gravitational constant)
M = 1.9891e30       # kg (mass of the Sun)
m = 5.9722e24       # kg (mass of the Earth)
AU = 149597870700   # m (1 astronomical unit)

SECONDS_IN_YEAR = 365.25 * 24 * 3600


def uppgift1():
    """Code for uppgift 1, which is exercise 8.12 from the coursebook."""
    r_perihelion = 1.4710e11    # m (Earth's distance at perihelion)
    v_perihelion = 3.0287e4     # m·s⁻¹ (Earth's linear velocity at perihelion)
    h = 3600                    # s (step size - 1 hour)
    years = 5
    steps = int(years * SECONDS_IN_YEAR / h)

    def a(r, _):
        """Return the acceleration of the Earth at position `r` relative to the Sun."""
        return -G*M*r/(np.linalg.norm(r)**3)

    t, v, r = verlet(a, 0, [0, v_perihelion], [r_perihelion, 0], h, steps)

    plot_8_12_a(r)

    gpe = -G*M*m/(np.linalg.norm(r, axis=1))
    ke = 0.5 * m * np.linalg.norm(v, axis=1)**2
    e = gpe + ke
    t_years = t / SECONDS_IN_YEAR
    plot_8_12_b(t_years, gpe, ke, e)
    plot_8_12_c(t_years, e)


def plot_8_12_a(r):
    """Plot the graph for exercise 8.12 a)."""
    plt.plot(r[:, 0]/AU, r[:, 1]/AU, color="tab:purple", label="Earth's orbit")
    plt.scatter(0, 0, marker="$☼$", color="yellow", s=400, label="The Sun", zorder=10)
    plt.gca().set_aspect("equal")
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.5))
    plt.gca().yaxis.set_major_locator(MultipleLocator(0.5))
    plt.grid()
    plt.xlabel("(AU)")
    plt.ylabel("(AU)")
    plt.title("Earth's orbit around the Sun")
    plt.legend(loc="center", bbox_to_anchor=(0.5, 0.7), markerscale=0.8)
    plt.show()


def plot_8_12_b(t_years, gpe, ke, e):
    """Plot the graph for exercise 8.12 b)."""
    plt.plot(t_years, gpe, label="GPE", color="deepskyblue")
    plt.plot(t_years, ke, label="KE", color="tab:orange")
    plt.plot(t_years, e, label="Total Energy", color="tab:green")
    plt.xlabel("Time (years)")
    plt.ylabel("Energy (J)")
    plt.title("Energy over time for Verlet-estimated Earth orbit")
    plt.legend()
    plt.show()


def plot_8_12_c(t_years, e):
    """Plot the graph for exercise 8.12 c), as the relative change in total energy."""
    plt.plot(t_years, e, color="tab:green")
    plt.xlabel("Time (years)")
    plt.ylabel("Energy (J)")
    plt.title("Total energy over time for Verlet-estimated Earth orbit")
    plt.show()


def verlet(a, t0: float, v0: npt.ArrayLike, r0: npt.ArrayLike, h: float, steps: int):
    """Execute the Verlet method for solving a second order differential equation.

    The equation should be of the form d²r/dt² = a(r, t).
    The parameters t0, v0, r0 give the initial values (v = dr/dt). v0, r0 must have the same shape.
    The parameter `h` is the step size, and `steps` is the number of steps.

    Returns arrays of t, v, r.
    """
    t = t0 + np.arange(0, steps + 1) * h
    shape = (steps + 1, np.asarray(r0, dtype=float).size)
    v = np.empty(shape)
    r = np.empty(shape)
    v[0] = v0
    r[0] = r0

    v_half = v[0] + (h/2) * a(r[0], t[0])   # v_half ≡ v[i+0.5]
    for i in range(steps):
        r[i+1] = r[i] + h*v_half
        a_next = a(r[i+1], t[i+1])
        v[i+1] = v_half + (h/2) * a_next
        v_half += h*a_next

    return t, v, r


if __name__ == "__main__":
    uppgift1()
