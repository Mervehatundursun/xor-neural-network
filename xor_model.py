import numpy as np


# XOR truth table
X = np.array(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ],
    dtype=np.float64,
)
y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def train_single_layer(epochs: int = 10000, lr: float = 0.1, seed: int = 42):
    """Single-layer perceptron/logistic regression (cannot solve XOR perfectly)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=0.5, size=(2, 1))
    b = np.zeros((1,))

    for _ in range(epochs):
        z = X @ w + b
        y_hat = sigmoid(z)
        dz = y_hat - y

        dw = (X.T @ dz) / len(X)
        db = dz.mean(axis=0)

        w -= lr * dw
        b -= lr * db

    return w, b


def predict_single_layer(w: np.ndarray, b: np.ndarray):
    probs = sigmoid(X @ w + b)
    preds = (probs >= 0.5).astype(int)
    return probs, preds


def train_two_layer(epochs: int = 15000, lr: float = 0.1, hidden: int = 4, seed: int = 42):
    """Two-layer neural network (2 -> hidden -> 1) trained with backprop."""
    rng = np.random.default_rng(seed)

    W1 = rng.normal(scale=0.5, size=(2, hidden))
    b1 = np.zeros((1, hidden))
    W2 = rng.normal(scale=0.5, size=(hidden, 1))
    b2 = np.zeros((1, 1))

    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        dz2 = y_hat - y
        dW2 = (a1.T @ dz2) / len(X)
        db2 = dz2.mean(axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * a1 * (1.0 - a1)
        dW1 = (X.T @ dz1) / len(X)
        db1 = dz1.mean(axis=0, keepdims=True)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    return W1, b1, W2, b2


def predict_two_layer(W1, b1, W2, b2):
    a1 = sigmoid(X @ W1 + b1)
    probs = sigmoid(a1 @ W2 + b2)
    preds = (probs >= 0.5).astype(int)
    return probs, preds


def print_results(title: str, probs: np.ndarray, preds: np.ndarray):
    print(f"\n--- {title} ---")
    for i in range(len(X)):
        print(
            f"Girdi: {X[i].astype(int)} -> Olasilik: {probs[i, 0]:.4f} -> Tahmin: {preds[i, 0]}"
        )
    acc = (preds == y).mean()
    print(f"Dogruluk: {acc:.2f}")


def main():
    print("XOR deneyi baslatildi.")

    w, b = train_single_layer()
    p1, y1 = predict_single_layer(w, b)
    print_results("Tek Katmanli Perceptron", p1, y1)

    W1, b1, W2, b2 = train_two_layer()
    p2, y2 = predict_two_layer(W1, b1, W2, b2)
    print_results("Iki Katmanli Sinir Agi", p2, y2)


if __name__ == "__main__":
    main()
