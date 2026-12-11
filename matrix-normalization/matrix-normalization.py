import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    
    match norm_type:
        case "l1":
            m = np.asarray(matrix)
            l1 = np.sum(np.absolute(m), dtype=np.float64, axis=axis, keepdims=True)
            l1 = np.where(l1 == 0, 1, l1)
            return np.true_divide(m, l1)
        case "l2":
            m = np.asarray(matrix)
            l2 = np.sqrt(np.sum(np.square(m), dtype=np.float64, axis=axis, keepdims=True))
            l2 = np.where(l2 == 0, 1, l2)
            return np.true_divide(m, l2)
        case "max":
            m = np.asarray(matrix)
            max = np.max(m, axis=axis, keepdims=True)
            max = np.where(max == 0, 1.0, max)
            return np.true_divide(m, max)

    