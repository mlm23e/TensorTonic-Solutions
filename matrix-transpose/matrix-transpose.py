import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # get the number of rows in A
    n = len(A)
    # get the number of columns in A
    m = len(A[0])
    # if elements of A are of type "int"
    if type(A[0][0]) is type(0):
        # create an matrix of size (m x n)
        matrix_t = np.ndarray(shape=(m, n), dtype = int)
        # transpose
        for row in range(n):
            for column in range(m):
                matrix_t[column][row] = A[row][column]
    else :
        # create an matrix of size (m x n)
        matrix_t = np.ndarray(shape=(m, n))
        # transpose
        for row in range(n):
            for column in range(m):
                matrix_t[column][row] = A[row][column]  
    return matrix_t
