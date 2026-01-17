import os, json
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from src.utils.helpers import ensure_dirs

def evaluate_model(model, val_ds, class_names, report_dir):
    y_pred = model.predict(val_ds)
    y_pred_classes = tf.argmax(y_pred, axis=1)
    y_true = tf.concat([y for _, y in val_ds], axis=0)
    y_true_classes = tf.argmax(y_true, axis=1)

    report = classification_report(y_true_classes, y_pred_classes, target_names=class_names, output_dict=True)
    ensure_dirs(report_dir)
    with open(os.path.join(report_dir, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(y_true_classes, y_pred_classes)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.savefig(os.path.join(report_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()
