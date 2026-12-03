import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# repo root; models are the ones the car uses
FACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(FACE_DIR, "src", "robopet_perception", "models")

DATA = os.path.join(FACE_DIR, "data/embeddings.npz")
OUT = os.path.join(MODELS, "face_classifier.npz")

# Softmax training settings
EPOCHS = 300
LR = 0.5
L2 = 1e-3


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_softmax(X, y_idx, n_classes, seed=0):
    """Multinomial logistic regression trained by full-batch gradient descent."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (n_classes, X.shape[1]))
    b = np.zeros(n_classes)
    Y = np.eye(n_classes)[y_idx]
    losses = []
    for _ in range(EPOCHS):
        P = softmax(X @ W.T + b)
        loss = -np.mean(np.log(P[np.arange(len(y_idx)), y_idx] + 1e-12)) + 0.5 * L2 * np.sum(W * W)
        losses.append(loss)
        G = (P - Y) / len(y_idx)
        W -= LR * (G.T @ X + L2 * W)
        b -= LR * G.sum(axis=0)
    return W, b, np.array(losses)


def centroids_of(X, y, names):
    C = np.array([X[y == n].mean(axis=0) for n in names])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


d = np.load(DATA)
X = d["feats"]
y = d["people"]
s = d["sessions"]

X = X / np.linalg.norm(X, axis=1, keepdims=True)

names, counts = np.unique(y, return_counts=True)
for n, c in zip(names, counts):
    print(f"{n}: {c} faces")

if len(names) < 2:
    print("Need at least 2 people to train. Add more videos.")
    raise SystemExit

# Test on the last session if every person also appears in another session,
# otherwise fall back to a random split
sess_names = np.unique(s)
everyone_in_train = len(sess_names) > 1 and set(y[s == sess_names[-1]]) <= set(y[s != sess_names[-1]])
if everyone_in_train:
    test_sess = sess_names[-1]
    train = s != test_sess
    X_train, y_train = X[train], y[train]
    X_test, y_test = X[~train], y[~train]
    print(f"train on sessions != {test_sess}, test on {test_sess}")
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=0)
    print("no usable session split: random 75/25 split")

print(f"train: {len(y_train)}  test: {len(y_test)}")

to_idx = {n: i for i, n in enumerate(names)}
yi_train = np.array([to_idx[n] for n in y_train])

W, b, losses = train_softmax(X_train, yi_train, len(names))
print(f"\nsoftmax loss: start {losses[0]:.3f}, end {losses[-1]:.3f}")

preds = {
    "softmax (ours)": names[(X_test @ W.T + b).argmax(axis=1)],
    "nearest centroid": names[(X_test @ centroids_of(X_train, y_train, names).T).argmax(axis=1)],
    "knn (k=5)": KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).predict(X_test),
}
for name, pred in preds.items():
    print(f"\n{name} accuracy: {accuracy_score(y_test, pred):.3f}")
    print("labels:", list(names))
    print(confusion_matrix(y_test, pred, labels=names))

# Final model on all data
W, b, losses = train_softmax(X, np.array([to_idx[n] for n in y]), len(names))
np.savez(OUT, W=W, b=b, names=names, centroids=centroids_of(X, y, names), losses=losses)
print(f"\nsaved softmax weights to {OUT}")
