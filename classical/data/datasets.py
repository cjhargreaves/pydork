import numpy as np


def load_iris():
    X = np.loadtxt("classical/data/csv/iris.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
    species = np.loadtxt("classical/data/csv/iris.csv", delimiter=",", skiprows=1, usecols=5, dtype=str)
    y = np.where(species == "Iris-setosa", 1, 0)

    return X, y


def load_banknotes():
    data = np.loadtxt("classical/data/csv/banknotes.csv", delimiter=",")
    X = data[:, :4]
    y = data[:, 4].astype(int)

    return X, y


def load_wine():
    data = np.loadtxt("classical/data/csv/wine.csv", delimiter=";", skiprows=1)
    X = data[:, :11]
    y = data[:, 11]

    X = (X - X.mean(axis=0)) / X.std(axis=0)

    return X, y
