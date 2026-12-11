import numpy as np


def load_iris():
    X = np.loadtxt("data/iris.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
    species = np.loadtxt("data/iris.csv", delimiter=",", skiprows=1, usecols=5, dtype=str)
    y = np.where(species == "Iris-setosa", 1, 0)

    return X, y


def load_banknotes():
    data = np.loadtxt("data/banknotes.csv", delimiter=",")
    X = data[:, :4]
    y = data[:, 4].astype(int)

    return X, y
