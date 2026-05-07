"""
step2_data_analysis.py
-----------------------
Analyzes both datasets:
  - UTKFace: nationality distribution, age distribution, sample images
  - FER-2013: emotion class distribution, sample images

Run:
    python step2_data_analysis.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
import pandas as pd
from pathlib import Path
from collections import Counter
import config

os.makedirs("models", exist_ok=True)

NATIONALITY_COLORS = {
    "American": "#5588cc",
    "African" : "#cc7744",
    "Asian"   : "#55aa88",
    "Indian"  : "#cc5577",
    "Other"   : "#8877cc"
}


def analyze_utkface():
    face_dir = Path("data/raw/faces")
    if not face_dir.exists():
        print("[ERROR] UTKFace not found. Run step1_download_dataset.py first.")
        return

    images = list(face_dir.glob("**/*.jpg")) + list(face_dir.glob("**/*.png"))
    records = []

    for img_path in images:
        parts = img_path.name.split("_")
        try:
            age  = int(parts[0])
            race = int(parts[2])
            if 0 <= age <= 120 and 0 <= race <= 4:
                records.append({"age": age, "race": race,
                                 "nationality": config.NATIONALITY_CLASSES[race],
                                 "path": img_path})
        except:
            continue

    df = pd.DataFrame(records)
    print(f"\n── UTKFace Dataset ─────────────────────────────────")
    print(f"  Total valid images : {len(df)}")
    print(f"  Age range          : {df['age'].min()} – {df['age'].max()}")
    print(f"  Mean age           : {df['age'].mean():.1f}")
    for nat in config.NATIONALITY_CLASSES:
        n = len(df[df['nationality'] == nat])
        print(f"  {nat:12s}          {n} images")
    print(f"────────────────────────────────────────────────────")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("UTKFace Dataset Analysis", fontsize=14, fontweight="bold")

    # Nationality distribution
    nat_counts = df['nationality'].value_counts()
    colors = [NATIONALITY_COLORS.get(n, "#888888") for n in nat_counts.index]
    axes[0].bar(nat_counts.index, nat_counts.values, color=colors, edgecolor="#444", lw=0.7)
    axes[0].set_title("Nationality Distribution", fontweight="bold")
    axes[0].set_ylabel("Images")
    axes[0].tick_params(axis='x', rotation=20)
    for i, v in enumerate(nat_counts.values):
        axes[0].text(i, v + 50, str(v), ha="center", fontsize=9)

    # Age distribution
    axes[1].hist(df['age'], bins=25, color="#5588cc", edgecolor="white", lw=0.5)
    axes[1].set_title("Age Distribution", fontweight="bold")
    axes[1].set_xlabel("Age")
    axes[1].set_ylabel("Count")

    # Age by nationality (box plot)
    data_by_nat = [df[df['nationality'] == n]['age'].values
                   for n in config.NATIONALITY_CLASSES]
    bp = axes[2].boxplot(data_by_nat, labels=config.NATIONALITY_CLASSES, patch_artist=True)
    for patch, nat in zip(bp['boxes'], config.NATIONALITY_CLASSES):
        patch.set_facecolor(NATIONALITY_COLORS.get(nat, "#888888"))
        patch.set_alpha(0.7)
    axes[2].set_title("Age by Nationality", fontweight="bold")
    axes[2].tick_params(axis='x', rotation=20)

    plt.tight_layout()
    plt.savefig("models/utkface_analysis.png", dpi=130)
    plt.show()
    plt.close()
    print("[✓] Saved → models/utkface_analysis.png")

    # Sample images grid
    fig2, axes2 = plt.subplots(len(config.NATIONALITY_CLASSES), 5, figsize=(13, 10))
    fig2.suptitle("Sample Images per Nationality (UTKFace)", fontsize=13, fontweight="bold")

    for r, nat in enumerate(config.NATIONALITY_CLASSES):
        nat_df = df[df['nationality'] == nat]
        samples = nat_df.sample(min(5, len(nat_df)))
        for c, (_, row) in enumerate(samples.iterrows()):
            img = cv2.imread(str(row['path']))
            if img is not None:
                img = cv2.cvtColor(cv2.resize(img, (100, 100)), cv2.COLOR_BGR2RGB)
                axes2[r][c].imshow(img)
            axes2[r][c].axis("off")
            if c == 0:
                axes2[r][c].set_title(f"{nat}\nAge:{row['age']}",
                                       fontsize=8, fontweight="bold",
                                       color=NATIONALITY_COLORS.get(nat, "#333"))

    plt.tight_layout()
    plt.savefig("models/sample_nationality_images.png", dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()
    print("[✓] Saved → models/sample_nationality_images.png")
    return df


def analyze_fer2013():
    emo_dir = Path("data/raw/emotions/train")
    if not emo_dir.exists():
        print("[ERROR] FER-2013 not found. Run step1_download_dataset.py first.")
        return

    class_counts = {}
    for cls in sorted(emo_dir.iterdir()):
        if cls.is_dir():
            count = len(list(cls.glob("*.jpg")))
            class_counts[cls.name] = count

    print(f"\n── FER-2013 Emotion Dataset ─────────────────────────")
    total = sum(class_counts.values())
    print(f"  Total images : {total}")
    for cls, cnt in class_counts.items():
        print(f"  {cls:12s}  {cnt} images")
    print(f"────────────────────────────────────────────────────")

    colors = ["#e05555","#cc7733","#aa55cc","#55aa55","#5588cc","#4488aa","#cc9933"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("FER-2013 Emotion Dataset Analysis", fontsize=13, fontweight="bold")

    axes[0].bar(list(class_counts.keys()), list(class_counts.values()),
                color=colors[:len(class_counts)], edgecolor="#444", lw=0.7)
    axes[0].set_title("Emotion Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Images")
    axes[0].tick_params(axis='x', rotation=25)

    axes[1].pie(list(class_counts.values()), labels=list(class_counts.keys()),
                colors=colors[:len(class_counts)], autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Emotion Proportion", fontweight="bold")

    plt.tight_layout()
    plt.savefig("models/fer2013_analysis.png", dpi=130)
    plt.show()
    plt.close()
    print("[✓] Saved → models/fer2013_analysis.png")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 2 — DATA LOADING & INITIAL ANALYSIS")
    print("=" * 55)
    analyze_utkface()
    analyze_fer2013()
    print("\n[✓] Analysis complete! Now run: python step3_preprocess.py")
