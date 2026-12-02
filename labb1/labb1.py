import numpy as np


def lu_decompose(A: np.array, y: np.array):
    """Return the solutions x to Ax=y."""
    U = A.copy()
    y = y.copy()
    n = len(y)

    L = np.zeros((n, n), float)

    # Gaussian elimination
    for m in range(n):

        # Divide by the diagonal element
        div = U[m, m]
        L[m, m] = div
        U[m, :] /= div
        y[m] /= div

        # Now subtract from the lower rows
        for i in range(m+1, n):
            mult = U[i, m]
            L[i, m] = mult
            U[i, :] -= mult * U[m, :]
            y[i] -= mult * y[m]

    # Backsubstitution
    x = np.empty(n, float)
    for m in range(n-1, -1, -1):
        x[m] = y[m]
        for i in range(m+1, n):
            x[m] -= U[m, i] * x[i]

    return L, U


if __name__ == "__main__":
    M = np.array([[2, 1, 4, 1],
               [3, 4, -1, -1],
               [1, -4, 1, 5],
               [2, -2, 1, 3]], float)
    v = np.array([-4, 3, 9, 7], float)
    L, U = lu_decompose(M, v)
    print(L)
    print(U)
    print(L @ U)