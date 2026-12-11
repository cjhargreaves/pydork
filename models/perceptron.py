import numpy as np


# model params  - weights and biases
# forward pass  - weighted sum and acitvation
# activation    - step function
# error         - actual minus predicted
# learning algo - perceptron update rule
# hyperparams   - learning rate, epochs
# converges     - no more mistakes

class Perceptron:

    def __init__(self, n_features, learn=0.01):

        self.w = np.zeros(n_features)
        self.b = 0.0
        self.learn = learn

    def train(self, X, y, epochs=100):

        for i in range(epochs):
            mistakes = 0

            for x, y_label in zip(X, y):
                y_hat = self.predict(x)
                error = y_label - y_hat
                self.w = self.w + (self.learn * error * x)
                self.b = self.b + (self.learn * error)

                if error == 1 or error == -1:
                    mistakes += 1

            print(f"epoch {i + 1} | mistakes {mistakes} | w {self.w} | b {self.b}")

            if mistakes == 0:
                break


    def predict(self, x):
        a = self.w @ x + self.b

        if a > 0:
            return 1
        else:
            return 0











