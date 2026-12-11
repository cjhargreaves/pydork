from models.logistic_regression import Logistic
from data import load_banknotes, train_test_split
from tests.evaluate import evaluate

X, y = load_banknotes()
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = Logistic(n_features=4)
model.train(X_train, y_train, epochs=100)
evaluate(model, X_test, y_test)
