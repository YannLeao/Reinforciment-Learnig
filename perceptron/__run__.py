import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

from dataset.two_moons import make_moons
from perceptron import Perceptron

def plot_learning_curve(errors, title="Learning Curve"):
    plt.plot(errors)
    plt.xlabel("Number of epochs")
    plt.ylabel("MSE")
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_decision_boundary(model, X, y, title="Testing Result"):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    z = z.reshape(xx.shape)

    plt.contourf(xx, yy, z, alpha=0.3, cmap=plt.cm.binary)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.binary, edgecolors="k")
    plt.title(title)
    plt.show()


def run_experiment(distance, n_epochs=50):
    x, y = make_moons(distance=distance)
    model = Perceptron(input_dimension=2, n_epochs=n_epochs)
    model.fit(x, y)

    plot_learning_curve(model.errors_, title=f"Learning Curve (Distance = {distance})")
    plot_decision_boundary(model, x, y, title=f"Testing Result (Distance = {distance})")


if __name__ == "__main__":
    run_experiment(distance=0.5)  # separable case
    run_experiment(distance=-4)  # non-separable case
