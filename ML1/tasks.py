import numpy as np


# 2 points
def euclidean_distance(X, Y) -> np.ndarray:
    return np.sqrt(np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=-1))


# 2 points
def cosine_distance(X, Y) -> np.ndarray:
    A = np.sum(X[:, np.newaxis] ** 2, axis=-1)
    B = np.sum(Y[:, np.newaxis] ** 2, axis=-1)
    C = A[:, np.newaxis] * B[np.newaxis, :]
    return 1 - np.sum(X[:, np.newaxis] * Y[np.newaxis, :] / np.sqrt(C), axis=-1)


# 1 point
def manhattan_distance(X, Y) -> np.ndarray:
    return np.sum(abs(X[:, np.newaxis] - Y[np.newaxis, :]), axis=-1)
