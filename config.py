"""
config.py — Central settings for Nationality Detection System
"""

import cv2

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR         = "data/raw"
TRAIN_DIR           = "data/train"
VAL_DIR             = "data/val"
TEST_DIR            = "data/test"

NATIONALITY_MODEL   = "models/nationality_model.h5"
EMOTION_MODEL       = "models/emotion_model.h5"
AGE_MODEL           = "models/age_model.h5"
HISTORY_PATH        = "models/training_history.npy"

# ── Haar Cascade ──────────────────────────────────────────────────────────────
FACE_CASCADE_PATH   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ── Model Input Sizes ─────────────────────────────────────────────────────────
FACE_IMG_SIZE       = (128, 128)
EMOTION_IMG_SIZE    = (48, 48)

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE          = 32
EPOCHS              = 30
LEARNING_RATE       = 0.001

# ── Nationality Classes (UTKFace race labels) ─────────────────────────────────
# UTKFace: 0=White, 1=Black, 2=Asian, 3=Indian, 4=Others
NATIONALITY_CLASSES = ["American", "African", "Asian", "Indian", "Other"]
NUM_NATIONALITY     = len(NATIONALITY_CLASSES)

# ── Emotion Classes (FER-2013) ────────────────────────────────────────────────
EMOTION_CLASSES     = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
NUM_EMOTIONS        = len(EMOTION_CLASSES)

# ── Age Groups ────────────────────────────────────────────────────────────────
AGE_BINS            = [0, 12, 18, 25, 35, 50, 65, 200]
AGE_LABELS          = ["Child(0-12)", "Teen(13-18)", "Young(19-25)",
                       "Adult(26-35)", "Middle(36-50)", "Senior(51-65)", "Elder(65+)"]

# ── Dress Colour Detection (OpenCV HSV ranges) ────────────────────────────────
DRESS_COLORS = {
    "Red"    : ([0,   70,  50], [10,  255, 255]),
    "Orange" : ([11,  70,  50], [25,  255, 255]),
    "Yellow" : ([26,  70,  50], [34,  255, 255]),
    "Green"  : ([35,  40,  40], [85,  255, 255]),
    "Blue"   : ([86,  40,  40], [125, 255, 255]),
    "Purple" : ([126, 40,  40], [155, 255, 255]),
    "Pink"   : ([156, 40,  40], [175, 255, 255]),
    "White"  : ([0,   0,   200], [180, 30,  255]),
    "Black"  : ([0,   0,   0],  [180, 255, 50]),
    "Gray"   : ([0,   0,   50], [180, 30,  200]),
}

# ── Logic: what to show per nationality ──────────────────────────────────────
NATIONALITY_FEATURES = {
    "Indian"   : ["nationality", "emotion", "age", "dress_colour"],
    "American" : ["nationality", "emotion", "age"],
    "African"  : ["nationality", "emotion", "dress_colour"],
    "Asian"    : ["nationality", "emotion"],
    "Other"    : ["nationality", "emotion"],
}

# ── Colors (BGR OpenCV) ───────────────────────────────────────────────────────
BOX_COLOR   = (0, 200, 200)
TEXT_COLOR  = (255, 255, 255)
