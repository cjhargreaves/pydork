import numpy as np


class Logistic:

    def __init__(self, n_features, learn=0.01, threshold=0.5):
        
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.learn = learn
        self.threshold = threshold

    
    def train(self, X, y, epochs=100):
        for epoch in range(epochs):
            errors = []
            for x, y_true in zip(X, y):
                y_pred = self._probability(x)
                error = (y_true - y_pred) ** 2
                errors.append(error)

                grad_w = (y_pred - y_true) * x
                grad_b = (y_pred - y_true)

                self.w = self.w - (self.learn * grad_w)
                self.b = self.b - (self.learn * grad_b)
            print(f"mse: ", np.mean(errors))




    def predict(self, x):
        if self._probability(x) >= self.threshold:
            return 1
        else:
            return 0

    def _probability(self, x):
        z = self.w @ x + self.b
        return self._sigmoid(z)

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
