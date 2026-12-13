from core.engine import Value
from core.graph import draw_dot


# def lol():
# 
#     h = 0.001
# 
#     a = Value(2.0, label="a")
#     b = Value(-3.0, label="b")
#     c = Value(10.0, label="c")
#     e = a * b; e.label = "e"
#     d = e + c; d.label = "d"
#     f = Value(-2.0, label="f")
#     L = d * f; L.label = "L"
#     L1 = L.data
# 
#     a = Value(2.0, label="a")
#     b = Value(-3.0, label="b")
#     c = Value(10.0, label="c")
#     e = a * b; e.label = "e"
#     d = e + c; d.label = "d"
#     f = Value(-2.0, label="f")
#     L = d * f; L.label = "L"
#     L2 = L.data
# 
#     print((L2 - L1)/h)

# manual
a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(10.0, label="c")
e = a * b; e.label = "e"
d = e + c; d.label = "d"
f = Value(-2.0, label="f")
L = d * f; L.label = "L"

# locally applying chain rule

# dL/dL
L.grad = 1.0

# dL/df = dL/dL * dL/df
# dL/dd = dL/dL * dL/dd
f.grad = 4.0
d.grad = -2.0

# dL/dc = dL/dd * dd/dc
# dL/de = dL/dd * dd/de
c.grad = -2.0 
e.grad = -2.0

# dL/da = dL/de * de/da
# dL/db = dL/de * de/db
a.grad = (-3.0 * -2.0) # dL/da = dL/de * de/da
b.grad = (2.0 * -2.0)

# draw_dot(L).render("core/graph", format="png", view=True, cleanup=True)

# multilayer manually
# # inputs
# x1 = Value(2.0, label='x1')
# x2 = Value(0.0, label='x2')
# # weights
# w1 = Value(-3.0, label='w1')
# w2 = Value(1.0, label='w2')
# # bias
# b = Value(6.88137, label='b')
# 
# x1w1 = x1*w1; x1w1.label = 'x1*w1'
# x2w2 = x2*w2; x2w2.label = 'x2*w2'
# x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
# 
# n = x1w1x2w2 + b; n.label = 'n'
# o = n.tanh(); o.label = 'o'
# # do/dn = 1 - o**2
# 
# n.grad = 0.5
# o.grad = 1.0
# 
# # local derivative of + = 1.0
# x1w1x2w2.grad = 0.5
# b.grad = 0.5
# 
# # x2w2 and x1w1 is also + = 1.0
# x1w1.grad = 0.5
# x2w2.grad = 0.5
# 
# x1.grad = w1.data * x1w1.grad
# w1.grad = x1.data * x1w1.grad
# x2.grad = w2.data * x2w2.grad
# w2.grad = x2.data * x2w2.grad

# draw_dot(o).render("core/graph", format="png", view=True, cleanup=True)

# # using _backward one at a time
# # inputs
# x1 = Value(2.0, label='x1')
# x2 = Value(0.0, label='x2')
# # weights
# w1 = Value(-3.0, label='w1')
# w2 = Value(1.0, label='w2')
# # bias
# b = Value(6.88137, label='b')
# 
# x1w1 = x1*w1; x1w1.label = 'x1*w1'
# x2w2 = x2*w2; x2w2.label = 'x2*w2'
# x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
# n = x1w1x2w2 + b; n.label = 'n'
# o = n.tanh(); o.label = 'o'
# 
# o.grad = 1.0
# o._backward()
# n._backward()
# x1w1x2w2._backward()
# x1w1._backward()
# x2w2._backward()
# 
# draw_dot(o).render("core/graph", format="png", view=True, cleanup=True)

# # final backprop for one neuron
# # inputs
# x1 = Value(2.0, label='x1')
# x2 = Value(0.0, label='x2')
# # weights
# w1 = Value(-3.0, label='w1')
# w2 = Value(1.0, label='w2')
# # bias
# b = Value(6.88137, label='b')
# 
# x1w1 = x1*w1; x1w1.label = 'x1*w1'
# x2w2 = x2*w2; x2w2.label = 'x2*w2'
# x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
# n = x1w1x2w2 + b; n.label = 'n'
# o = n.tanh(); o.label = 'o'
# 
# # backward call
# o.backward()
# draw_dot(o).render("core/graph", format="png", view=True, cleanup=True)

# inputs
x1 = Value(2.0, label='x1')
x2 = Value(0.0, label='x2')
# weights
w1 = Value(-3.0, label='w1')
w2 = Value(1.0, label='w2')
# bias
b = Value(6.88137, label='b')

x1w1 = x1*w1; x1w1.label = 'x1*w1'
x2w2 = x2*w2; x2w2.label = 'x2*w2'
x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
n = x1w1x2w2 + b; n.label = 'n'

e = (2*n).exp()
o = (e - 1) / (e + 1)
o.label = 'o'
o.backward()
draw_dot(o).render("core/graph", format="png", view=True, cleanup=True)
