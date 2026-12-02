import numpy as np


def lu(A: np.array):
    """Return an LU decomposition of A."""
    if not A.shape[0] == A.shape[1]:
        raise ValueError("`A` must be a square a matrix.")

    n = A.shape[0]
    U = A.copy()
    L = np.zeros((n, n), float)
    P = np.identity(n)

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


if __name__ == "__main__":
    M = np.array([[2, 1, 4, 1],
               [3, 4, -1, -1],
               [1, -4, 1, 5],
               [2, -2, 1, 3]], float)
    v = np.array([-4, 3, 9, 7], float)
    L, U = lu(M)
    print(L)
    print(U)
    print(L @ U)
