import numpy as np

class Linear:

    def __init__(self, n_features, learn=0.01):

        self.w = np.zeros(n_features)
        self.b =0.0
        self.learn = learn


    def train(self, X, y, epochs=100):

        for epoch in range(epochs):
            for x, y_true in zip(X, y):
                y_pred = self.predict(x)
                mse = self.loss(y_true, y_pred)

                grad_w = -2 * (np.mean((y_true - y_pred)) * x)
                grad_b = -2 * np.mean((y_true - y_pred))


                self.w = self.w - (self.learn * grad_w)
                self.b = self.b - (self.learn * grad_b)

            

    def predict(self, x):
        return self.w @ x + self.b

    def loss(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)
    




