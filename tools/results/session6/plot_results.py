from pathlib import Path
import hashlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.inference.classifier import GestureModel
from src.inference.hand_landmarks import FEATURE_COLS

csv = Path(sys.argv[1])
out = Path(__file__).resolve().parent
checkpoint = root / "checkpoints/gesture_model.npz"
model = GestureModel(checkpoint)
data = pd.read_csv(csv)
labels = model.classes
if data.empty or not data.label.isin(labels).all():
    raise ValueError("Expected a nonempty labelled recording with known classes")
pred = [model.predict(row)[0] for row in data[FEATURE_COLS].to_numpy()]
counts = confusion_matrix(data.label, pred, labels=labels)
report = classification_report(data.label, pred, labels=labels, output_dict=True, zero_division=0)
pd.DataFrame(counts, index=pd.Index(labels, name="Actual"), columns=labels).to_csv(out / "confusion.csv")
metrics = pd.DataFrame(report).T.loc[labels]
metrics.to_csv(out / "metrics.csv", index_label="gesture", float_format="%.6f")

fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(counts, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Session 6 | Frame classifications")
fig.tight_layout()
fig.savefig(out / "confusion.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
y = np.arange(len(labels))
for offset, metric, color in [(-0.19, "precision", "#176785"), (0.19, "recall", "#af5519")]:
    values = metrics[metric].to_numpy() * 100
    bars = ax.barh(y + offset, values, 0.35, label=metric.title(), color=color)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, 116)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Percent")
ax.set_title("Session 6 | Precision and recall by gesture")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout()
fig.savefig(out / "gesture-metrics.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Correct frames:", counts.trace(), "/", counts.sum())
print("Macro F1:", report["macro avg"]["f1-score"])
for path in (checkpoint, csv):
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
