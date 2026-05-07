"""
step1_download_dataset.py
--------------------------
Downloads TWO datasets from Kaggle:

  1. UTKFace Dataset — for nationality (race) + age
     kaggle.com/datasets/jangedoo/utkface-new
     ~20,000 real face photos
     Filename format: <age>_<gender>_<race>_<timestamp>.jpg
     Race: 0=White/American, 1=Black/African, 2=Asian, 3=Indian, 4=Other

  2. FER-2013 Dataset — for emotion detection
     kaggle.com/datasets/msambare/fer2013
     ~35,000 grayscale face images
     7 emotion classes

HOW TO SETUP KAGGLE API KEY:
  1. Go to kaggle.com → Profile photo → Settings
  2. Scroll to API section → Click "Create New Token"
  3. kaggle.json downloads automatically
  4. Place at: C:\\Users\\<you>\\.kaggle\\kaggle.json

Then run:
    python step1_download_dataset.py
"""

import os
from pathlib import Path
import config


def check_kaggle():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"\n[ERROR] kaggle.json not found at: {kaggle_json}")
        print("  1. Go to kaggle.com → Settings → API → Create New Token")
        print(f"  2. Place kaggle.json at: {kaggle_json}")
        return False
    return True


def download_utkface():
    out = Path("data/raw/faces")
    out.mkdir(parents=True, exist_ok=True)
    print("\n[INFO] Downloading UTKFace dataset (~200 MB) …")
    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "jangedoo/utkface-new", path=str(out), unzip=True
    )
    images = list(out.glob("**/*.jpg")) + list(out.glob("**/*.png"))
    print(f"[✓] UTKFace → {out}  ({len(images)} images)")


def download_fer2013():
    out = Path("data/raw/emotions")
    out.mkdir(parents=True, exist_ok=True)
    print("\n[INFO] Downloading FER-2013 dataset (~60 MB) …")
    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "msambare/fer2013", path=str(out), unzip=True
    )
    print(f"[✓] FER-2013 → {out}")


def show_summary():
    print("\n── Dataset Summary ─────────────────────────────────")

    face_dir = Path("data/raw/faces")
    if face_dir.exists():
        imgs = list(face_dir.glob("**/*.jpg"))
        race_counts = {i: 0 for i in range(5)}
        for img in imgs:
            try:
                race = int(img.name.split("_")[2])
                if race in race_counts:
                    race_counts[race] += 1
            except:
                pass
        labels = ["American", "African", "Asian", "Indian", "Other"]
        print("  UTKFace (Nationality/Age):")
        for i, label in enumerate(labels):
            print(f"    {label:12s}  {race_counts[i]} images")

    emo_dir = Path("data/raw/emotions/train")
    if emo_dir.exists():
        print("  FER-2013 (Emotions):")
        for cls in sorted(emo_dir.iterdir()):
            if cls.is_dir():
                count = len(list(cls.glob("*.jpg")))
                print(f"    {cls.name:12s}  {count} images")

    print("────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: python step2_data_analysis.py")


if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 1 — DOWNLOADING NATIONALITY + EMOTION DATASETS")
    print("=" * 55)

    if not check_kaggle():
        exit(1)

    try:
        download_utkface()
        download_fer2013()
        show_summary()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nManual download:")
        print("  1. UTKFace: kaggle.com/datasets/jangedoo/utkface-new")
        print("     → Extract into: data/raw/faces/")
        print("     → Filenames: <age>_<gender>_<race>_<timestamp>.jpg")
        print("")
        print("  2. FER-2013: kaggle.com/datasets/msambare/fer2013")
        print("     → Extract into: data/raw/emotions/")
        print("     → Should have: train/ and test/ subfolders")
