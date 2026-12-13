from nn.neuron import MLP
from core.graph import draw_dot
import numpy as np

x = [2.0, 3.0, -1.0]
n = MLP(3, [4, 4, 1])

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

ys = [1.0, -1.0, -1.0, 1.0]

for k in range(100):
    # forward pass
    ypred = [n(x) for x in xs]
    # loss
    loss = sum([(yout - ygt)**2 for ygt, yout in zip(ys, ypred)])
    # backward pass
    for p in n.parameters():
        p.grad = 0.0
    loss.backward()
    # update (gradient descent)
    for p in n.parameters():
        p.data += -0.01 * p.grad

    print(k, loss.data)

print(ypred)




