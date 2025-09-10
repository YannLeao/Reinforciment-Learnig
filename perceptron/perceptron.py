import numpy as np


class Perceptron:
    def __init__(self, input_dimension, learning_rate=0.01, n_epochs=100):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.weights = np.random.randn(input_dimension + 1) * 0.01  # (Including bias +1)
        self.errors_ = []

    def predict(self, x):
        x_bias = np.c_[np.ones(x.shape[0]), x]
        return np.where(
            np.dot(x_bias, self.weights) > 0, 1, -1
        )

    def fit(self, x, y):
        x_bias = np.c_[np.ones(x.shape[0]), x]
        for epochs in range(self.n_epochs):
            for xi, yi in zip(x_bias, y):
                y_pred = np.sign(np.dot(xi, self.weights))
                update = self.learning_rate * (yi - y_pred)
                if update != 0:
                    self.weights += update * xi

            y_pred_all = self.predict(x)
            mse = np.mean((y - y_pred_all) ** 2) / 2
            self.errors_.append(mse)
