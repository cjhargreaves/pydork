import numpy as np


def train_test_split(X, y, test_size=0.2):
    random = np.random.default_rng(seed=0)
    order = random.permutation(len(X))

    X = X[order]
    y = y[order]

    n_test = int(len(X) * test_size)
    n_train = len(X) - n_test

    X_train = X[:n_train]
    X_test = X[n_train:]

    y_train = y[:n_train]
    y_test = y[n_train:]

    return X_train, X_test, y_train, y_test
