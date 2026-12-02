import numpy as np


def lu_decompose(A: np.array):
    """Return an LU decomposition of A."""
    if not A.shape[0] == A.shape[1]:
        raise ValueError("`A` must be a square a matrix.")

    n = A.shape[0]
    U = A.copy()
    L = np.zeros((n, n), float)

    # Gaussian elimination
    for m in range(n):
        # Divide by the diagonal element
        div = U[m, m]
        U[m, :] /= div
        L[m, m] = div

        # Now subtract from the lower rows
        for i in range(m+1, n):
            mult = U[i, m]
            U[i, :] -= mult * U[m, :]
            L[i, m] = mult

    return L, U


if __name__ == "__main__":
    M = np.array([[2, 1, 4, 1],
               [3, 4, -1, -1],
               [1, -4, 1, 5],
               [2, -2, 1, 3]], float)
    v = np.array([-4, 3, 9, 7], float)
    L, U = lu_decompose(M)
    print(L)
    print(U)
    print(L @ U)
