from classical.linear_regression import Linear
from classical.data import load_wine, train_test_split
from classical.tests.evaluate import evaluate_regression

X, y = load_wine()
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = Linear(n_features=11, learn=0.001)
model.train(X_train, y_train, epochs=100)
evaluate_regression(model, X_test, y_test)
