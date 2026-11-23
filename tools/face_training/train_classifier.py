import os
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

FACE_DIR = os.path.expanduser("~/robopet_face")

DATA = os.path.join(FACE_DIR, "data/embeddings.npz")
OUT = os.path.join(FACE_DIR, "models/face_classifier.joblib")

d = np.load(DATA)
X = d["feats"]
y = d["people"]
s = d["sessions"]

X = X / np.linalg.norm(X, axis=1, keepdims=True)

names, counts = np.unique(y, return_counts=True)
for n, c in zip(names, counts):
    print(f"{n}: {c} faces")

if len(names) < 2:
    print("Need at least 2 people (or an 'unknown' class) to train. Add more videos.")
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

models = {
    "knn": KNeighborsClassifier(n_neighbors=5),
    "svm": SVC(kernel="linear", probability=True),
}

best_name, best_acc = None, -1
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"\n{name} accuracy: {acc:.3f}")
    print("labels:", list(names))
    print(confusion_matrix(y_test, pred, labels=names))
    if acc > best_acc:
        best_name, best_acc = name, acc

best = models[best_name]
best.fit(X, y)
joblib.dump(best, OUT)
print(f"\nsaved {best_name} (test acc {best_acc:.3f}) to {OUT}")
