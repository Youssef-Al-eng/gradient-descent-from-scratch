import numpy as np


# ── Optimizers ──────────────────────────────────────────────────────────────

class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr
        self.name = "SGD"

    def update(self, params, grads):
        return {k: params[k] - self.lr * grads[k] for k in params}

    def reset(self): pass


class RMSProp:
    def __init__(self, lr=0.01, decay=0.9, eps=1e-8):
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self.cache = {}
        self.name = "RMSProp"

    def update(self, params, grads):
        updated = {}
        for k in params:
            self.cache[k] = self.decay * self.cache.get(k, 0) + (1 - self.decay) * grads[k] ** 2
            updated[k] = params[k] - self.lr * grads[k] / (np.sqrt(self.cache[k]) + self.eps)
        return updated

    def reset(self):
        self.cache = {}


class Adam:
    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0
        self.name = "Adam"

    def update(self, params, grads):
        self.t += 1
        updated = {}
        for k in params:
            self.m[k] = self.beta1 * self.m.get(k, 0) + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v.get(k, 0) + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            updated[k] = params[k] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return updated

    def reset(self):
        self.m = {}
        self.v = {}
        self.t = 0


# ── Linear Regression ───────────────────────────────────────────────────────

def generate_linear_data(n=100, noise=0.3, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, n)
    y = 2.0 * X + 1.5 + rng.normal(0, noise, n)
    return X, y


def mse_loss(X, y, w, b):
    pred = w * X + b
    return np.mean((pred - y) ** 2)


def mse_grads(X, y, w, b):
    pred = w * X + b
    err = pred - y
    return {"w": 2 * np.mean(err * X), "b": 2 * np.mean(err)}


def run_linear_regression(X, y, optimizer, epochs=200, batch_size=None):
    params = {"w": 0.0, "b": 0.0}
    optimizer.reset()
    losses = []
    param_history = [{"w": params["w"], "b": params["b"]}]

    n = len(X)
    for _ in range(epochs):
        if batch_size is None:
            grads = mse_grads(X, y, params["w"], params["b"])
        else:
            idx = np.random.choice(n, min(batch_size, n), replace=False)
            grads = mse_grads(X[idx], y[idx], params["w"], params["b"])
        params = optimizer.update(params, grads)
        losses.append(mse_loss(X, y, params["w"], params["b"]))
        param_history.append({"w": params["w"], "b": params["b"]})

    return losses, params, param_history


# ── Logistic Regression ─────────────────────────────────────────────────────

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -100, 100)))


def generate_binary_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    X0 = rng.normal([-1.5, -1.5], 0.8, (n // 2, 2))
    X1 = rng.normal([1.5, 1.5], 0.8, (n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=float)
    return X, y


def bce_loss(X, y, w, b):
    z = X @ w + b
    p = sigmoid(z)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def bce_grads(X, y, w, b):
    z = X @ w + b
    p = sigmoid(z)
    err = p - y
    return {"w": X.T @ err / len(y), "b": np.mean(err)}


def run_logistic_regression(X, y, optimizer, epochs=300, batch_size=None):
    params = {"w": np.zeros(X.shape[1]), "b": 0.0}
    optimizer.reset()
    losses = []
    n = len(X)

    for _ in range(epochs):
        if batch_size is None:
            grads = bce_grads(X, y, params["w"], params["b"])
        else:
            idx = np.random.choice(n, min(batch_size, n), replace=False)
            grads = bce_grads(X[idx], y[idx], params["w"], params["b"])
        params = optimizer.update(params, grads)
        losses.append(bce_loss(X, y, params["w"], params["b"]))

    return losses, params


def accuracy(X, y, w, b):
    return np.mean((sigmoid(X @ w + b) >= 0.5).astype(float) == y)
