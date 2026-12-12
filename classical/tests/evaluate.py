def evaluate(model, X, y):
    correct = 0

    for i in range(len(X)):
        y_hat = model.predict(X[i])

        if y_hat == y[i]:
            correct += 1

    print(correct, "out of", len(X))


def evaluate_regression(model, X, y):
    total = 0

    for i in range(len(X)):
        y_hat = model.predict(X[i])
        error = y[i] - y_hat
        total += error ** 2

    print("test mse:", total / len(X))
