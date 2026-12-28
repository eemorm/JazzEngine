import numpy as np

x = np.array([0, 1, 2, 3, 4], dtype=float)
y = np.array([1, 3, 5, 7, 9], dtype=float)

w = 3.61
b = 10

learningRate = 0.01
loss = 0

for i in range(2000):
    predictions = w * x + b
    errors = predictions - y

    loss = np.mean(errors ** 2)

    dw = 2 * np.mean(errors * x)
    db = 2 * np.mean(errors)

    w -= learningRate * dw
    b -= learningRate * db

print(w, b)
print(loss)

userInput = float(input("Enter a number: "))
prediction = w * userInput + b

print("Prediction:", prediction)