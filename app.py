"""
app.py — Nationality Detection System (Streamlit UI)
-----------------------------------------------------
Detects nationality, emotion, age, and dress colour
from face images with nationality-specific feature logic:

  Indian   → nationality + emotion + age + dress colour
  American → nationality + emotion + age
  African  → nationality + emotion + dress colour
  Asian    → nationality + emotion
  Other    → nationality + emotion

Run:
    streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import time
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(
    page_title="Nationality Detection System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background-color: #0f1117; }
h1, h2, h3 { color: #e8e8f0 !important; }

.result-card {
    background: #1a1a2e;
    border: 0.5px solid #2a2a4a;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 8px 0;
}
.nat-indian   { border-left: 4px solid #ff9933; }
.nat-american { border-left: 4px solid #3366cc; }
.nat-african  { border-left: 4px solid #cc7733; }
.nat-asian    { border-left: 4px solid #33aa77; }
.nat-other    { border-left: 4px solid #8877cc; }

.tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    margin: 2px;
}
.tag-nat  { background:#1a2a4a; color:#88aaee; }
.tag-emo  { background:#2a1a3a; color:#bb88ee; }
.tag-age  { background:#1a3a2a; color:#88eebb; }
.tag-col  { background:#3a2a1a; color:#eecc88; }

.field-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0;
    border-bottom: 0.5px solid #2a2a3e;
    font-size: 14px;
    color: #ccccdd;
}
.field-label { color: #888aaa; font-size: 13px; min-width: 120px; }
.field-value { font-weight: 500; color: #e0e0f0; font-size: 14px; }

.colour-swatch {
    display: inline-block;
    width: 18px; height: 18px;
    border-radius: 50%;
    border: 1px solid #444;
    vertical-align: middle;
    margin-right: 6px;
}
</style>
""", unsafe_allow_html=True)

import config
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─────────────────────────────────────────────────────────────────────────────
# NATIONALITY THEME COLORS
# ─────────────────────────────────────────────────────────────────────────────

NAT_STYLE = {
    "Indian"   : {"css": "nat-indian",   "hex": "#ff9933", "flag": "🇮🇳"},
    "American" : {"css": "nat-american", "hex": "#3366cc", "flag": "🇺🇸"},
    "African"  : {"css": "nat-african",  "hex": "#cc7733", "flag": "🌍"},
    "Asian"    : {"css": "nat-asian",    "hex": "#33aa77", "flag": "🌏"},
    "Other"    : {"css": "nat-other",    "hex": "#8877cc", "flag": "🌐"},
}

SWATCH_HEX = {
    "Red":"#e03333","Orange":"#e07733","Yellow":"#cccc33","Green":"#33aa55",
    "Blue":"#3366cc","Purple":"#8833cc","Pink":"#dd55aa","White":"#dddddd",
    "Black":"#222222","Gray":"#888888"
}


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    from tensorflow.keras.models import load_model as kl

    nat_model = kl(config.NATIONALITY_MODEL) if Path(config.NATIONALITY_MODEL).exists() else None
    emo_model = kl(config.EMOTION_MODEL)     if Path(config.EMOTION_MODEL).exists()     else None
    age_model = kl(config.AGE_MODEL)         if Path(config.AGE_MODEL).exists()         else None

    nat_cls = np.load("models/nationality_classes.npy", allow_pickle=True).item() \
              if Path("models/nationality_classes.npy").exists() else None
    emo_cls = np.load("models/emotion_classes.npy", allow_pickle=True).item() \
              if Path("models/emotion_classes.npy").exists() else None
    age_cls = np.load("models/age_classes.npy", allow_pickle=True).item() \
              if Path("models/age_classes.npy").exists() else None

    return nat_model, emo_model, age_model, nat_cls, emo_cls, age_cls


@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(config.FACE_CASCADE_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def predict_class(model, img_arr, class_dict, fallback_labels):
    pred = model.predict(img_arr, verbose=0)[0]
    idx  = int(np.argmax(pred))
    conf = float(pred[idx])
    if class_dict:
        inv = {v: k for k, v in class_dict.items()}
        label = inv.get(idx, fallback_labels[min(idx, len(fallback_labels)-1)])
    else:
        label = fallback_labels[min(idx, len(fallback_labels)-1)]
    return label, conf, pred


def detect_nationality(model, face_bgr, cls_dict):
    face = cv2.resize(face_bgr, config.FACE_IMG_SIZE)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    inp  = np.expand_dims(face.astype("float32") / 255.0, 0)
    return predict_class(model, inp, cls_dict, config.NATIONALITY_CLASSES)


def detect_emotion(model, face_bgr, cls_dict):
    face = cv2.resize(face_bgr, config.EMOTION_IMG_SIZE)
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    inp  = np.expand_dims(np.expand_dims(gray.astype("float32")/255.0, -1), 0)
    return predict_class(model, inp, cls_dict, config.EMOTION_CLASSES)


def detect_age(model, face_bgr, cls_dict):
    face = cv2.resize(face_bgr, config.FACE_IMG_SIZE)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    inp  = np.expand_dims(face.astype("float32") / 255.0, 0)
    return predict_class(model, inp, cls_dict, config.AGE_LABELS)


def detect_dress_colour(frame_bgr, face_x, face_y, face_w, face_h):
    """
    Analyse the region BELOW the face (clothing area).
    Returns the dominant colour name.
    """
    h_frame, w_frame = frame_bgr.shape[:2]
    # Clothing region: start just below chin, extend 1.5x face height down
    y1 = min(face_y + face_h, h_frame)
    y2 = min(face_y + int(face_h * 2.5), h_frame)
    x1 = max(face_x, 0)
    x2 = min(face_x + face_w, w_frame)

    if y2 <= y1 or x2 <= x1:
        return "Unknown", "#888888"

    roi    = frame_bgr[y1:y2, x1:x2]
    hsv    = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best_colour, best_count = "Unknown", 0

    for colour_name, (lo, hi) in config.DRESS_COLORS.items():
        lo_arr = np.array(lo, dtype=np.uint8)
        hi_arr = np.array(hi, dtype=np.uint8)
        mask   = cv2.inRange(hsv, lo_arr, hi_arr)
        count  = int(np.sum(mask > 0))
        if count > best_count:
            best_count  = count
            best_colour = colour_name

    hex_code = SWATCH_HEX.get(best_colour, "#888888")
    return best_colour, hex_code


def analyse_frame(frame, models_tuple, cascade):
    nat_model, emo_model, age_model, nat_cls, emo_cls, age_cls = models_tuple

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

    annotated = frame.copy()
    people    = []

    for i, (fx, fy, fw, fh) in enumerate(faces):
        face_roi = frame[fy:fy+fh, fx:fx+fw]
        result   = {"person_id": i + 1}

        # ── Nationality ───────────────────────────────────────────────────────
        nationality, nat_conf = "Other", 0.0
        if nat_model:
            nationality, nat_conf, _ = detect_nationality(nat_model, face_roi, nat_cls)
        result["nationality"] = nationality
        result["nat_conf"]    = nat_conf

        features = config.NATIONALITY_FEATURES.get(nationality,
                   config.NATIONALITY_FEATURES["Other"])

        # ── Emotion ───────────────────────────────────────────────────────────
        emotion, emo_conf = "Neutral", 0.0
        if emo_model and "emotion" in features:
            emotion, emo_conf, _ = detect_emotion(emo_model, face_roi, emo_cls)
        result["emotion"]  = emotion
        result["emo_conf"] = emo_conf

        # ── Age ───────────────────────────────────────────────────────────────
        age_label = None
        if age_model and "age" in features:
            age_label, _, _ = detect_age(age_model, face_roi, age_cls)
        result["age"] = age_label

        # ── Dress Colour ──────────────────────────────────────────────────────
        dress_colour, dress_hex = None, None
        if "dress_colour" in features:
            dress_colour, dress_hex = detect_dress_colour(frame, fx, fy, fw, fh)
        result["dress_colour"] = dress_colour
        result["dress_hex"]    = dress_hex

        people.append(result)

        # ── Draw on frame ─────────────────────────────────────────────────────
        style = NAT_STYLE.get(nationality, NAT_STYLE["Other"])
        hex_c = style["hex"]
        r, g, b = int(hex_c[1:3],16), int(hex_c[3:5],16), int(hex_c[5:7],16)
        color_bgr = (b, g, r)

        cv2.rectangle(annotated, (fx, fy), (fx+fw, fy+fh), color_bgr, 2)

        # Label lines
        lines = [f"P{i+1}: {nationality} {nat_conf:.0%}",
                 f"Emotion: {emotion}"]
        if age_label:
            lines.append(f"Age: {age_label}")
        if dress_colour:
            lines.append(f"Dress: {dress_colour}")

        for j, line in enumerate(lines):
            y_pos = fy - 5 - (len(lines) - 1 - j) * 20
            if y_pos < 10:
                y_pos = fy + fh + 20 + j * 20
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(annotated, (fx, y_pos - th - 4),
                          (fx + tw + 8, y_pos + 2), color_bgr, -1)
            cv2.putText(annotated, line, (fx + 4, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)

    return annotated, people


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌍 Nationality Detector")
    st.markdown("---")
    st.markdown("**What gets predicted per nationality**")

    feature_table = {
        "🇮🇳 Indian"  : "Nationality + Emotion + Age + Dress Colour",
        "🇺🇸 American": "Nationality + Emotion + Age",
        "🌍 African"  : "Nationality + Emotion + Dress Colour",
        "🌏 Asian"    : "Nationality + Emotion",
        "🌐 Other"    : "Nationality + Emotion",
    }
    for nat, feats in feature_table.items():
        st.markdown(f"**{nat}**  \n{feats}")
        st.markdown("")

    st.markdown("---")
    st.markdown("**Datasets**")
    st.markdown("[UTKFace (Kaggle)](https://www.kaggle.com/datasets/jangedoo/utkface-new)")
    st.markdown("[FER-2013 (Kaggle)](https://www.kaggle.com/datasets/msambare/fer2013)")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────────────────────

models_tuple = load_models()
face_cascade  = load_face_cascade()
nat_model     = models_tuple[0]

st.title("🌍 Nationality Detection System")
st.markdown("Upload a real photo — detects nationality, emotion, age & dress colour based on the person's origin.")

if nat_model is None:
    st.error("⚠️ Models not found! Please run `python step4_train.py` first.")

tab1, tab2, tab3 = st.tabs(["📷 Image Detection", "🎥 Video Detection", "📊 Model Metrics"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Upload an Image")
    uploaded = st.file_uploader("Choose a photo", type=["jpg","jpeg","png","bmp","webp"],
                                key="img_up")

    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col_orig, col_result = st.columns(2)
        with col_orig:
            st.markdown("**📥 Input Image**")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        with st.spinner("Analysing faces …"):
            t0 = time.time()
            annotated, people = analyse_frame(frame, models_tuple, face_cascade)
            elapsed = time.time() - t0

        with col_result:
            st.markdown("**📤 Detection Result**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

        # ── Stats bar ─────────────────────────────────────────────────────────
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("People Detected", len(people))
        m2.metric("Nationalities",   len(set(p["nationality"] for p in people)))
        m3.metric("Emotions Found",  len(set(p["emotion"] for p in people)))
        m4.metric("Inference Time",  f"{elapsed*1000:.0f} ms")

        # ── Per-person results ────────────────────────────────────────────────
        if people:
            st.markdown("### 📋 Detailed Results")

            for p in people:
                nat   = p["nationality"]
                style = NAT_STYLE.get(nat, NAT_STYLE["Other"])
                css   = style["css"]
                flag  = style["flag"]

                features = config.NATIONALITY_FEATURES.get(nat,
                           config.NATIONALITY_FEATURES["Other"])

                rows_html = f"""
                <div class="field-row">
                    <span class="field-label">🌐 Nationality</span>
                    <span class="field-value">{flag} {nat}</span>
                    <span style="color:#666;font-size:12px;">({p['nat_conf']:.0%})</span>
                </div>
                <div class="field-row">
                    <span class="field-label">😊 Emotion</span>
                    <span class="field-value">{p['emotion']}</span>
                    <span style="color:#666;font-size:12px;">({p['emo_conf']:.0%})</span>
                </div>
                """

                if p.get("age") and "age" in features:
                    rows_html += f"""
                <div class="field-row">
                    <span class="field-label">🎂 Age Group</span>
                    <span class="field-value">{p['age']}</span>
                </div>
                """
                if p.get("dress_colour") and "dress_colour" in features:
                    swatch = SWATCH_HEX.get(p["dress_colour"], "#888")
                    rows_html += f"""
                <div class="field-row">
                    <span class="field-label">👕 Dress Colour</span>
                    <span class="field-value">
                        <span class="colour-swatch" style="background:{swatch};"></span>
                        {p['dress_colour']}
                    </span>
                </div>
                """

                st.markdown(f"""
                <div class="result-card {css}">
                    <div style="font-size:15px; font-weight:500; color:#e0e0f0; margin-bottom:10px;">
                        Person {p['person_id']}
                    </div>
                    {rows_html}
                </div>
                """, unsafe_allow_html=True)

            # Confidence chart for first person
            if people and models_tuple[0]:
                st.markdown("---")
                st.markdown("**Nationality Confidence (All Classes)**")
                nat_model, _, _, nat_cls, _, _ = models_tuple
                face_cascade_local = face_cascade
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade_local.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
                if len(faces) > 0:
                    fx, fy, fw, fh = faces[0]
                    face_roi = frame[fy:fy+fh, fx:fx+fw]
                    _, _, all_preds = detect_nationality(nat_model, face_roi, nat_cls)

                    fig, ax = plt.subplots(figsize=(9, 3))
                    colors  = [NAT_STYLE[n]["hex"] for n in config.NATIONALITY_CLASSES]
                    ax.bar(config.NATIONALITY_CLASSES, all_preds, color=colors, edgecolor="#333", lw=0.6)
                    ax.set_ylim(0, 1); ax.set_ylabel("Confidence")
                    ax.set_title("Nationality Prediction Confidence", fontweight="bold")
                    ax.set_facecolor("#1a1a2e")
                    fig.patch.set_facecolor("#0f1117")
                    ax.tick_params(colors="white")
                    ax.yaxis.label.set_color("white")
                    ax.title.set_color("white")
                    plt.tight_layout()
                    st.pyplot(fig); plt.close()

            # Save button
            if st.button("💾 Save Result"):
                os.makedirs(config.OUTPUT_DIR, exist_ok=True)
                from datetime import datetime
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = f"{config.OUTPUT_DIR}/result_{ts}.jpg"
                cv2.imwrite(path, annotated)
                st.success(f"Saved → {path}")
        else:
            st.info("No faces detected. Try a clearer photo with a visible face.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VIDEO DETECTION
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Upload a Video")
    vid_file = st.file_uploader("Choose a video", type=["mp4","avi","mov","mkv"],
                                key="vid_up")

    if vid_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read()); tfile.close()

        cap0 = cv2.VideoCapture(tfile.name)
        ret0, first = cap0.read(); cap0.release()

        col_p, col_c = st.columns([3, 1])
        if ret0:
            col_p.markdown("**Preview (first frame)**")
            col_p.image(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), use_column_width=True)

        start = col_c.button("▶ Start")
        stop  = col_c.button("⏹ Stop")

        if start:
            placeholder = st.empty()
            info_ph     = st.empty()
            cap = cv2.VideoCapture(tfile.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            idx = 0
            seen_nats = {}

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                idx += 1
                if idx % 3 != 0: continue

                ann, people = analyse_frame(frame, models_tuple, face_cascade)
                placeholder.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                                  use_column_width=True)

                for p in people:
                    seen_nats[p["nationality"]] = seen_nats.get(p["nationality"], 0) + 1

                info_ph.markdown(
                    f"Frame {idx} | People: {len(people)} | "
                    + " | ".join([f"{n}: {c}" for n, c in seen_nats.items()])
                )
                time.sleep(max(0, 1.0/fps - 0.02))

            cap.release()
            os.unlink(tfile.name)
            st.success("Video processing complete.")
            if seen_nats:
                st.markdown("**Nationalities detected in video:**")
                for n, c in seen_nats.items():
                    st.markdown(f"  {NAT_STYLE[n]['flag']} **{n}**: detected in {c} frames")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Model Performance Metrics")

    plots = {
        "UTKFace Dataset Analysis"          : "models/utkface_analysis.png",
        "Sample Nationality Images"         : "models/sample_nationality_images.png",
        "FER-2013 Emotion Analysis"         : "models/fer2013_analysis.png",
        "Nationality Model — Training"      : "models/nationality_training.png",
        "Emotion Model — Training"          : "models/emotion_training.png",
        "Age Model — Training"              : "models/age_training.png",
        "Nationality Model — Evaluation"    : "models/nationality_eval.png",
        "Emotion Model — Evaluation"        : "models/emotion_eval.png",
        "Age Model — Evaluation"            : "models/age_eval.png",
    }

    any_found = False
    for title, path in plots.items():
        if Path(path).exists():
            any_found = True
            st.markdown(f"**{title}**")
            st.image(path, use_column_width=True)
            st.markdown("---")

    if not any_found:
        st.info("""Run all steps first:
```
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
```""")

    for fname, label in [
        ("models/nationality_eval_metrics.npy", "Nationality Model"),
        ("models/emotion_eval_metrics.npy",     "Emotion Model"),
        ("models/age_eval_metrics.npy",         "Age Model"),
    ]:
        if Path(fname).exists():
            m = np.load(fname, allow_pickle=True).item()
            st.markdown(f"**{label}**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",  f"{m['accuracy']*100:.1f}%")
            c2.metric("Precision", f"{m['precision']*100:.1f}%")
            c3.metric("Recall",    f"{m['recall']*100:.1f}%")
            c4.metric("F1-Score",  f"{m['f1']*100:.1f}%")
            st.markdown("---")
