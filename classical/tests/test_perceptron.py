from classical.perceptron import Perceptron
from classical.data import load_banknotes, train_test_split
from classical.tests.evaluate import evaluate

X, y = load_banknotes()
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = Perceptron(n_features=4)
model.train(X_train, y_train, epochs=100)
evaluate(model, X_test, y_test)
