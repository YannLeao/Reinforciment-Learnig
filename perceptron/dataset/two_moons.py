import numpy as np


def make_moons(n_samples=1000, radius=10, width=6, distance=1, noise=0.1):
    # Região A (arco superior)
    theta = np.pi * np.random.rand(n_samples)
    r = radius + width * (np.random.rand(n_samples) - 0.5)
    x1 = r * np.cos(theta)
    y1 = r * np.sin(theta)
    x1 = np.c_[x1, y1] + noise * np.random.randn(n_samples, 2)

    # Região B (arco inferior deslocado)
    theta = np.pi * np.random.rand(n_samples)
    r = radius + width * (np.random.rand(n_samples) - 0.5)
    x2 = r * np.cos(theta) + radius  # desloca para direita
    y2 = -r * np.sin(theta) - distance  # desloca para baixo
    x2 = np.c_[x2, y2] + noise * np.random.randn(n_samples, 2)

    x = np.vstack([x1, x2])
    y = np.hstack([np.ones(n_samples), -np.ones(n_samples)])

    return x, y
