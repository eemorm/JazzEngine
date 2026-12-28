import numpy as np

x = np.array([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
    [2, 3],
    [3, 2]
], dtype=float)

y = np.array([5, 8, 7, 10, 17, 18], dtype=float)

w = np.array([0.5, 0.5], dtype=float)
b = 0.0

learningRate = 0.01
loss = 0

for i in range(2000):
    predictions = x @ w + b
    errors = predictions - y
    loss = np.mean(errors ** 2)

    for n in range(2):
        dw = 2 * np.mean(errors * x[:, n])
        w[n] -= learningRate * dw

    db = 2 * np.mean(errors)
    b -= learningRate * db

print(w, b)
print(loss)