import numpy as np

class Linear:

    def __init__(self, n_features, learn=0.01):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.learn = learn


    def train(self, X, y, epochs=100):
        for epoch in range(epochs):
            sqaured_errors = []
            for x, y_true in zip(X, y):
                y_pred = self.predict(x)
                error = y_true - y_pred
                sq_error = error ** 2
                sqaured_errors.append(sq_error)
                

                grad_w = -2 * error * x
                grad_b = -2 * error
                self.w = self.w - (self.learn * grad_w)
                self.b = self.b - (self.learn * grad_b)

            print("mse:", np.mean(sqaured_errors))

            

    def predict(self, x):
        return self.w @ x + self.b
    




