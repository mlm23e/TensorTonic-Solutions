import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    m = np.asarray(matrix, dtype=np.float64)
    match norm_type:
        case "l1":
            l1 = np.sum(np.absolute(m), dtype=np.float64, axis=axis, keepdims=True)
            l1 = np.where(l1 == 0, 1, l1)
            return np.true_divide(m, l1, out=m)
        case "l2":
            l2 = np.sqrt(np.sum(np.square(m), dtype=np.float64, axis=axis, keepdims=True))
            l2 = np.where(l2 == 0, 1, l2)
            return np.true_divide(m, l2, out=m)
        case "max":
            mx_infinity = np.max(np.absolute(m), axis=axis, keepdims=True)
            mx_infinity = np.where(mx_infinity == 0, 1.0, mx_infinity)
            return np.divide(m, mx_infinity, out=m)

    