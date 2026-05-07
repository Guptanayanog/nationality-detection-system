"""
step3_preprocess.py
--------------------
Prepares BOTH datasets:

  UTKFace (Nationality + Age):
    - Parses race/age from filename
    - Balances nationality classes (target 1500 per class)
    - Augments under-represented classes
    - Splits into train/val/test (75/15/10)

  FER-2013 (Emotion):
    - Balances 7 emotion classes
    - Splits into train/val/test

Run:
    python step3_preprocess.py
"""

import os
import shutil
import random
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import config

random.seed(42)
np.random.seed(42)


def augment_face(img: np.ndarray) -> list:
    """Standard face augmentations."""
    h, w = img.shape[:2]
    aug  = []
    aug.append(cv2.flip(img, 1))
    for angle in [10, -10, 15, -15]:
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        aug.append(cv2.warpAffine(img, M, (w, h)))
    aug.append(cv2.convertScaleAbs(img, alpha=1.25, beta=15))
    aug.append(cv2.convertScaleAbs(img, alpha=0.75, beta=-10))
    return aug


def preprocess_nationality(target=1500):
    """Balance, augment, split UTKFace by nationality."""
    face_dir = Path("data/raw/faces")
    images   = list(face_dir.glob("**/*.jpg")) + list(face_dir.glob("**/*.png"))

    # Group by nationality
    groups = {nat: [] for nat in config.NATIONALITY_CLASSES}
    for img_path in images:
        parts = img_path.name.split("_")
        try:
            race = int(parts[2])
            if 0 <= race < len(config.NATIONALITY_CLASSES):
                groups[config.NATIONALITY_CLASSES[race]].append(img_path)
        except:
            continue

    print("\n[INFO] Balancing nationality dataset …")
    balanced_dir = Path("data/balanced_nationality")

    for nat, imgs in groups.items():
        out = balanced_dir / nat
        out.mkdir(parents=True, exist_ok=True)

        if len(imgs) > target:
            imgs = random.sample(imgs, target)

        count = 0
        for img_path in tqdm(imgs, desc=f"  {nat:12s} (orig)"):
            img = cv2.imread(str(img_path))
            if img is None: continue
            img = cv2.resize(img, config.FACE_IMG_SIZE)
            cv2.imwrite(str(out / f"orig_{count}.jpg"), img)
            count += 1

        aug_idx = 0
        while count < target:
            src = cv2.imread(str(random.choice(imgs)))
            if src is None: continue
            src = cv2.resize(src, config.FACE_IMG_SIZE)
            for a in augment_face(src):
                if count >= target: break
                cv2.imwrite(str(out / f"aug_{aug_idx}.jpg"), a)
                count += 1; aug_idx += 1

        print(f"  {nat:12s} → {count} images")

    print("\n[INFO] Splitting nationality dataset …")
    _split("data/balanced_nationality",
           "data/train/nationality", "data/val/nationality", "data/test/nationality")


def preprocess_emotion(target=3000):
    """Balance and split FER-2013."""
    emo_train = Path("data/raw/emotions/train")
    emo_test  = Path("data/raw/emotions/test")

    if not emo_train.exists():
        print("[ERROR] FER-2013 not found.")
        return

    print("\n[INFO] Balancing emotion dataset …")
    balanced_dir = Path("data/balanced_emotion")

    all_classes = [f for f in emo_train.iterdir() if f.is_dir()]

    for cls_dir in all_classes:
        cls_name = cls_dir.name
        out = balanced_dir / cls_name
        out.mkdir(parents=True, exist_ok=True)

        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        # Add test images too
        test_cls = emo_test / cls_name
        if test_cls.exists():
            imgs += list(test_cls.glob("*.jpg"))

        if len(imgs) > target:
            imgs = random.sample(imgs, target)

        count = 0
        for img_path in tqdm(imgs, desc=f"  {cls_name:12s}"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            img = cv2.resize(img, config.EMOTION_IMG_SIZE)
            cv2.imwrite(str(out / f"{count}.jpg"), img)
            count += 1

        print(f"  {cls_name:12s} → {count} images")

    print("\n[INFO] Splitting emotion dataset …")
    _split("data/balanced_emotion",
           "data/train/emotion", "data/val/emotion", "data/test/emotion")


def _split(src, train_out, val_out, test_out, val=0.15, test=0.10):
    for cls_dir in Path(src).iterdir():
        if not cls_dir.is_dir(): continue
        imgs = list(cls_dir.glob("*.jpg"))
        random.shuffle(imgs)
        n = len(imgs)
        nt, nv = int(n * test), int(n * val)

        splits = {
            train_out: imgs[nt+nv:],
            val_out  : imgs[nt:nt+nv],
            test_out : imgs[:nt]
        }
        for base, split_imgs in splits.items():
            out = Path(base) / cls_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for p in split_imgs:
                shutil.copy(p, out / p.name)

        print(f"    {cls_dir.name:15s}  "
              f"train={len(splits[train_out])}  "
              f"val={len(splits[val_out])}  "
              f"test={len(splits[test_out])}")


if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 3 — BALANCING, AUGMENTATION & SPLITTING")
    print("=" * 55)

    if not Path("data/raw/faces").exists():
        print("[ERROR] Run step1_download_dataset.py first.")
        exit(1)

    preprocess_nationality(target=1500)
    preprocess_emotion(target=3000)

    print("\n[✓] Preprocessing done! Now run: python step4_train.py")
