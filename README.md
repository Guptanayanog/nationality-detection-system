# 🌍 Nationality Detection System — CNN + Streamlit

ML system that detects nationality from real face photos and predicts nationality-specific features using **real Kaggle datasets**.

---

## What Gets Predicted Per Nationality

| Nationality | Nationality | Emotion | Age | Dress Colour |
|-------------|:-----------:|:-------:|:---:|:------------:|
| 🇮🇳 Indian   | ✅ | ✅ | ✅ | ✅ |
| 🇺🇸 American | ✅ | ✅ | ✅ | ❌ |
| 🌍 African   | ✅ | ✅ | ❌ | ✅ |
| 🌏 Asian     | ✅ | ✅ | ❌ | ❌ |
| 🌐 Other     | ✅ | ✅ | ❌ | ❌ |

---

## Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `step1_download_dataset.py` | Download UTKFace + FER-2013 from Kaggle |
| 2 | `step2_data_analysis.py` | Distribution charts, sample images |
| 3 | `step3_preprocess.py` | Balance, augment, split datasets |
| 4 | `step4_train.py` | Train 3 CNN models |
| 5 | `step5_evaluate.py` | Confusion matrix, F1, accuracy |
| 6 | `streamlit run app.py` | Launch Streamlit UI |

---

## Datasets (Real Kaggle Photos)

| Dataset | Purpose | Images | Source |
|---------|---------|--------|--------|
| **UTKFace** | Nationality (race) + Age — real face photos | ~20,000 | [Kaggle](https://www.kaggle.com/datasets/jangedoo/utkface-new) |
| **FER-2013** | Emotion detection | ~35,000 | [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) |
| **Haar Cascade** | Face detection | — | Built into OpenCV |

### UTKFace Race Labels
```
0 = White / American
1 = Black / African
2 = Asian
3 = Indian
4 = Other
```

### Dress Colour Detection
Detected using **OpenCV HSV colour analysis** on the clothing region below the face — no separate ML model needed.

---

## Models Trained

| Model | Input | Output | Architecture |
|-------|-------|--------|-------------|
| Nationality | 128×128 RGB | 5 classes | 3 Conv blocks + Dense |
| Emotion | 48×48 Grayscale | 7 emotions | 3 Conv blocks + Dense |
| Age | 128×128 RGB | 7 age groups | 3 Conv blocks + Dense |

---

## Setup

```bash
git clone https://github.com/<username>/nationality-detection-system.git
cd nationality-detection-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Kaggle API Key
1. kaggle.com → Settings → API → Create New Token
2. Place `kaggle.json` at `C:\Users\<you>\.kaggle\kaggle.json`

---

## Run Order

```bash
python step1_download_dataset.py
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
streamlit run app.py
```
