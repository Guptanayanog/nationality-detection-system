"""
step4_train.py
---------------
Trains THREE CNN models:

  Model 1 — Nationality Classifier
    Input  : 128x128 RGB face
    Output : 5 nationalities (American, African, Asian, Indian, Other)
    Saved  : models/nationality_model.h5

  Model 2 — Emotion Detector
    Input  : 48x48 grayscale face
    Output : 7 emotions
    Saved  : models/emotion_model.h5

  Model 3 — Age Group Predictor
    Input  : 128x128 RGB face
    Output : 7 age groups
    Saved  : models/age_model.h5

Run:
    python step4_train.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

os.makedirs("models", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURES
# ══════════════════════════════════════════════════════════════════════════════

def build_face_cnn(num_classes: int, name: str) -> tf.keras.Model:
    """Shared CNN architecture for nationality and age (128x128 RGB)."""
    model = Sequential([
        Input(shape=(128, 128, 3)),

        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.2),

        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.25),

        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.3),

        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        BatchNormalization(), Dropout(0.4),
        Dense(num_classes, activation="softmax")
    ], name=name)

    model.compile(optimizer=Adam(config.LEARNING_RATE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_emotion_cnn() -> tf.keras.Model:
    """Lightweight CNN for 48x48 grayscale emotion images."""
    model = Sequential([
        Input(shape=(48, 48, 1)),

        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D(2,2), Dropout(0.25),

        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D(2,2), Dropout(0.25),

        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        GlobalAveragePooling2D(), Dropout(0.4),

        Dense(256, activation="relu"), Dropout(0.3),
        Dense(config.NUM_EMOTIONS, activation="softmax")
    ], name="EmotionDetector_CNN")

    model.compile(optimizer=Adam(config.LEARNING_RATE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# ══════════════════════════════════════════════════════════════════════════════
# DATA GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def face_gen(train_dir, val_dir, test_dir, color="rgb"):
    size = config.FACE_IMG_SIZE
    aug = ImageDataGenerator(
        rescale=1./255, rotation_range=15, horizontal_flip=True,
        width_shift_range=0.1, height_shift_range=0.1,
        zoom_range=0.1, brightness_range=[0.8, 1.2]
    )
    plain = ImageDataGenerator(rescale=1./255)
    kw = dict(target_size=size, color_mode=color,
               batch_size=config.BATCH_SIZE, class_mode="categorical")

    train = aug.flow_from_directory(train_dir, shuffle=True, **kw)
    val   = plain.flow_from_directory(val_dir, shuffle=False, **kw)
    test  = plain.flow_from_directory(test_dir, shuffle=False, **kw)
    return train, val, test


def emotion_gen():
    size = config.EMOTION_IMG_SIZE
    aug = ImageDataGenerator(
        rescale=1./255, rotation_range=10, horizontal_flip=True,
        zoom_range=0.1, brightness_range=[0.85, 1.15]
    )
    plain = ImageDataGenerator(rescale=1./255)
    kw = dict(target_size=size, color_mode="grayscale",
               batch_size=config.BATCH_SIZE, class_mode="categorical")

    train = aug.flow_from_directory("data/train/emotion",  shuffle=True,  **kw)
    val   = plain.flow_from_directory("data/val/emotion",  shuffle=False, **kw)
    test  = plain.flow_from_directory("data/test/emotion", shuffle=False, **kw)
    return train, val, test


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def get_callbacks(model_path):
    return [
        ModelCheckpoint(model_path, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=4, min_lr=1e-6, verbose=1)
    ]


def plot_history(history, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, label in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "loss", "Loss")
    ]:
        ax.plot(history.history[key], label="Train", color="#4488cc", lw=2)
        ax.plot(history.history[f"val_{key}"], label="Val",
                color="#cc5544", lw=2, ls="--")
        ax.set_title(f"{title} — {label}", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend(); ax.grid(alpha=0.3)
        if key == "accuracy":
            ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"models/{filename}", dpi=130)
    plt.show(); plt.close()
    print(f"[✓] Saved → models/{filename}")


def train_nationality():
    print("\n── Training Nationality Model ────────────────────────")
    if not Path("data/train/nationality").exists():
        print("[ERROR] Run step3_preprocess.py first."); return None

    tr, vl, te = face_gen("data/train/nationality",
                           "data/val/nationality",
                           "data/test/nationality", color="rgb")
    print(f"  Train:{tr.samples}  Val:{vl.samples}  Test:{te.samples}")
    print(f"  Classes: {tr.class_indices}")

    model = build_face_cnn(tr.num_classes, "NationalityClassifier")
    model.summary()
    history = model.fit(tr, validation_data=vl, epochs=config.EPOCHS,
                        callbacks=get_callbacks(config.NATIONALITY_MODEL))
    loss, acc = model.evaluate(te, verbose=0)
    print(f"  [✓] Test Accuracy: {acc*100:.2f}%  → {config.NATIONALITY_MODEL}")
    plot_history(history, "Nationality Model", "nationality_training.png")
    np.save("models/nationality_classes.npy", tr.class_indices)
    return acc


def train_emotion():
    print("\n── Training Emotion Model ────────────────────────────")
    if not Path("data/train/emotion").exists():
        print("[ERROR] Run step3_preprocess.py first."); return None

    tr, vl, te = emotion_gen()
    print(f"  Train:{tr.samples}  Val:{vl.samples}  Test:{te.samples}")

    model = build_emotion_cnn()
    model.summary()
    history = model.fit(tr, validation_data=vl, epochs=config.EPOCHS,
                        callbacks=get_callbacks(config.EMOTION_MODEL))
    loss, acc = model.evaluate(te, verbose=0)
    print(f"  [✓] Test Accuracy: {acc*100:.2f}%  → {config.EMOTION_MODEL}")
    plot_history(history, "Emotion Model", "emotion_training.png")
    np.save("models/emotion_classes.npy", tr.class_indices)
    return acc


def train_age():
    print("\n── Training Age Model ────────────────────────────────")
    if not Path("data/train/nationality").exists():
        print("[ERROR] Run step3_preprocess.py first."); return None

    # Reuse UTKFace but add age labels from filenames
    # We create age-labeled folders from the nationality dataset
    _prepare_age_dataset()

    if not Path("data/train/age").exists():
        print("[ERROR] Age dataset prep failed."); return None

    tr, vl, te = face_gen("data/train/age", "data/val/age",
                           "data/test/age", color="rgb")
    print(f"  Train:{tr.samples}  Val:{vl.samples}  Test:{te.samples}")

    model = build_face_cnn(tr.num_classes, "AgePredictor")
    model.summary()
    history = model.fit(tr, validation_data=vl, epochs=config.EPOCHS,
                        callbacks=get_callbacks(config.AGE_MODEL))
    loss, acc = model.evaluate(te, verbose=0)
    print(f"  [✓] Test Accuracy: {acc*100:.2f}%  → {config.AGE_MODEL}")
    plot_history(history, "Age Model", "age_training.png")
    np.save("models/age_classes.npy", tr.class_indices)
    return acc


def _prepare_age_dataset(target_per_bin=800):
    """Create age-binned folders from UTKFace."""
    import shutil
    face_dir = Path("data/raw/faces")
    images   = list(face_dir.glob("**/*.jpg"))

    bins   = config.AGE_BINS
    labels = config.AGE_LABELS
    groups = {l: [] for l in labels}

    for img_path in images:
        try:
            age = int(img_path.name.split("_")[0])
            for i, label in enumerate(labels):
                if bins[i] <= age < bins[i+1]:
                    groups[label].append(img_path); break
        except: continue

    import random
    for label, imgs in groups.items():
        if not imgs: continue
        sampled = random.sample(imgs, min(target_per_bin, len(imgs)))
        for split, ratio in [("train", 0.75), ("val", 0.15), ("test", 0.10)]:
            n   = int(len(sampled) * ratio)
            out = Path(f"data/{split}/age/{label}")
            out.mkdir(parents=True, exist_ok=True)
            start = {"train": 0, "val": int(len(sampled)*0.75),
                     "test" : int(len(sampled)*0.90)}[split]
            for p in sampled[start:start+n]:
                img = cv2.imread(str(p))
                if img is not None:
                    img = cv2.resize(img, config.FACE_IMG_SIZE)
                    dst = out / p.name
                    cv2.imwrite(str(dst), img)
    print("[✓] Age dataset prepared → data/train/age/")


if __name__ == "__main__":
    import cv2
    print("=" * 55)
    print("  STEP 4 — TRAINING ALL 3 MODELS")
    print("=" * 55)
    gpu = len(tf.config.list_physical_devices("GPU")) > 0
    print(f"[INFO] GPU: {'Available ✓' if gpu else 'Not found — using CPU'}\n")

    a1 = train_nationality()
    a2 = train_emotion()
    a3 = train_age()

    print("\n── Final Summary ──────────────────────────────────────")
    if a1: print(f"  Nationality Model : {a1*100:.2f}%")
    if a2: print(f"  Emotion Model     : {a2*100:.2f}%")
    if a3: print(f"  Age Model         : {a3*100:.2f}%")
    print("───────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: python step5_evaluate.py")
