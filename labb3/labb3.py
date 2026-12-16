import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt


plt.style.use("dark_background")


G = 6.6738e-11  # m³·kg⁻¹·s⁻² (gravitational constant)
M = 1.9891e30   # kg (mass of the Sun)
m = 5.9722e24   # kg (mass of the Earth)


def uppgift1():
    r_perihelion = 1.4710e11    # m (Earth's distance at perihelion)
    v_perihelion = 3.0287e4     # m·s⁻¹ (Earth's linear velocity at perihelion)
    h = 3600                    # s (step size)
    years = 5
    hours = years * 365 * 24

    def a(r, _):
        """Return the acceleration of the Earth at a given distance `r` from the Sun."""
        return -G*M*r/(np.linalg.norm(r)**3)

    t, v, r = verlet(a, 0, [0, v_perihelion], [r_perihelion, 0], h, hours)

    plt.plot(r[:, 0], r[:, 1])
    plt.gca().set_aspect("equal")
    plt.show()


    gpe = -G*M*m/(np.linalg.norm(r))
    ke = 0.5 * m * np.linalg.norm(v)**2
    e = gpe + ke

    plt.plot(t, gpe)
    plt.plot(t, ke)
    plt.plot(t, e)
    plt.show()






def verlet(a, t0: float, v0: npt.ArrayLike, r0: npt.ArrayLike, h: float, steps: int):
    """Execute the Verlet method for solving a second order differential equation.

    The equation should be of the form d²r/dt² = a(r), where r is a 2-vector.
    The parameters t0, v0, r0 should be the initial values (v = dr/dt).
    The parameter h is the step size, and `steps` is the numbers of steps.

    Returns arrays of t, v, r.
    """
    t = t0 + np.arange(0, steps + 1) * h
    shape = (steps + 1, 2)
    v = np.empty(shape)
    v_half = np.empty(shape)
    r = np.empty(shape)

    v[0] = v0
    r[0] = r0
    v_half[0] = v[0] + (h/2)*a(r[0], t[0])      # v_half[n] ≡ v_{n+0.5}

    for i in range(steps):
        r[i+1] = r[i] + h*v_half[i]
        a_next = a(r[i+1], t[i+1])
        v_half[i+1] = v_half[i] + h*a_next
        v[i+1] = v_half[i] + (h/2) * a_next

    return t, v, r


if __name__ == "__main__":
    uppgift1()
