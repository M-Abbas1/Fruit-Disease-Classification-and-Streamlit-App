import os, itertools
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def plot_confusion_matrix(cm, classes, normalize=True, save_path=None):
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], ".2f" if normalize else "d"),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    if save_path:
        ensure_dirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


