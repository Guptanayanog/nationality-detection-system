"""
step5_evaluate.py
------------------
Evaluates all 3 trained models on test sets.
Saves confusion matrices, accuracy plots, and metric reports.

Run:
    python step5_evaluate.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

os.makedirs("models", exist_ok=True)


def evaluate_model(model_path, test_dir, img_size, color_mode, title, filename):
    if not Path(model_path).exists():
        print(f"[SKIP] {model_path} not found.")
        return None

    model = load_model(model_path)
    gen   = ImageDataGenerator(rescale=1./255).flow_from_directory(
        test_dir, target_size=img_size, color_mode=color_mode,
        batch_size=config.BATCH_SIZE, class_mode="categorical", shuffle=False
    )

    y_pred = np.argmax(model.predict(gen, verbose=1), axis=1)
    y_true = gen.classes
    names  = list(gen.class_indices.keys())

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n── {title} ──────────────────────────────────")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(classification_report(y_true, y_pred, target_names=names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{title} — Evaluation", fontsize=13, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")
    axes[0].tick_params(axis='x', rotation=30)

    # Per-class accuracy bar
    per_cls = [accuracy_score(y_true[y_true==i], y_pred[y_true==i])
               if (y_true==i).sum() > 0 else 0 for i in range(len(names))]
    axes[1].bar(names, per_cls, color="#5588cc", edgecolor="#444", lw=0.6)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title("Per-Class Accuracy")
    axes[1].tick_params(axis='x', rotation=30)
    for i, v in enumerate(per_cls):
        axes[1].text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"models/{filename}", dpi=130)
    plt.show(); plt.close()
    print(f"[✓] Saved → models/{filename}")

    np.save(f"models/{filename.replace('.png','_metrics.npy')}", {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "classes": names, "per_class": dict(zip(names, per_cls))
    })
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 5 — MODEL EVALUATION")
    print("=" * 55)

    r1 = evaluate_model(
        config.NATIONALITY_MODEL, "data/test/nationality",
        config.FACE_IMG_SIZE, "rgb",
        "Nationality Model", "nationality_eval.png"
    )
    r2 = evaluate_model(
        config.EMOTION_MODEL, "data/test/emotion",
        config.EMOTION_IMG_SIZE, "grayscale",
        "Emotion Model", "emotion_eval.png"
    )
    r3 = evaluate_model(
        config.AGE_MODEL, "data/test/age",
        config.FACE_IMG_SIZE, "rgb",
        "Age Model", "age_eval.png"
    )

    print("\n── Final Results ─────────────────────────────────────")
    for name, r in [("Nationality", r1), ("Emotion", r2), ("Age", r3)]:
        if r:
            print(f"  {name:15s}  Acc: {r['accuracy']*100:.2f}%  "
                  f"F1: {r['f1']*100:.2f}%")
    print("──────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: streamlit run app.py")
