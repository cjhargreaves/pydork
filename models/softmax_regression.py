import numpy as np


# n_features - d inputs
# n_classes - k classes


class SoftmaxRegression:

    def __init__(self, n_features, n_classes, learn=0.01):

        self.W = np.zeros((n_classes, n_features))
        self.b = np.zeros(n_classes)
        self.learn = learn



    def train(self, X, y, epochs=100):

        for epoch in range(epochs):
            losses = []

            for x, y_true in zip(X, y):
                y_pred = self._probability(x)
                c = y_true
                y_true = np.zeros(len(y_pred))
                y_true[c] = 1

                grad_b = (y_pred - y_true)
                grad_w = (y_pred - y_true).reshape(-1, 1) * x
                self.W = self.W - (self.learn * grad_w)
                self.b = self.b - (self.learn * grad_b)
    

    
    # [0.67, 0.24, 0.09]
    # argmax to get the index of the biggest num
    def predict(self, x):
        return np.argmax(self._probability(x))

    
    def _probability(self, x):
        z = self.W @ x + self.b
        return self._softmax(z)

    # exp_z = np.exp(z)
    # exp_z / np.sum(ezp_z)
    def _softmax(self, z):
        e = np.exp(z - np.max(z))
        return e / np.sum(e)




