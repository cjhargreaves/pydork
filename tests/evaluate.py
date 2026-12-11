def evaluate(model, X, y):
    correct = 0

    for i in range(len(X)):
        y_hat = model.predict(X[i])

        if y_hat == y[i]:
            correct += 1

    print(correct, "out of", len(X))
