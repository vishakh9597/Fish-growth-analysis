import os
import sys

# ─── Add src folder to Python path FIRST ───
SRC_DIR = os.path.join(os.path.dirname(__file__), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import pickle

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from src.protein_recommendation import recommend_feed  # Safe to import now

# ─── Paths ───
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "model"
HYBRID_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "hybrid_model.pkl")
HEALTH_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "health_classifier.pkl")
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "best.pt")
IMAGE_FOLDER = "sample_images"

# ─── Cache model loading so Streamlit reruns don't reload them ───
@st.cache_resource(show_spinner=False)
def load_hybrid_model():
    with open(HYBRID_MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner=False)
def load_health_model():
    with open(HEALTH_MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner=False)
def load_yolo_model():
    if not os.path.exists(YOLO_MODEL_PATH):
        return None
    return YOLO(YOLO_MODEL_PATH)

# ─── Load Models ───
try:
    hybrid_model = load_hybrid_model()
except Exception as e:
    st.error(f" Error loading hybrid model: {e}")
    st.stop()

try:
    health_model = load_health_model()
except Exception as e:
    st.error(f" Error loading health classifier: {e}")
    st.stop()

yolo_model = load_yolo_model()
if yolo_model is None:
    st.warning(f"YOLO model not found at `{YOLO_MODEL_PATH}`. Image input will be disabled.")

species_list = list(hybrid_model.species_dict.keys())

# ─── Helper Functions ───
def predict_all(length1, length2, length3, height, width, species, temp):
    """
    Runs weight prediction, health classification, and feed recommendation.
    Returns a dict with all results.
    """
    # Weight prediction
    weight = hybrid_model.predict(length1, length2, length3, height, width, species)

    # Health prediction
    species_code = species_list.index(species)
    # NOTE: Ensure this feature order matches how health_model was trained.
    # Current order: [length1, length2, length3, height, width, species_code]
    X_new = [[length1, length2, length3, height, width, species_code]]
    health_status = health_model.predict(X_new)[0]

    # Feed recommendation
    recommendation = recommend_feed(
        species=species,
        current_weight=weight,
        length3=length3,
        health_status=health_status,
        fcr=1.5,
        temp=temp,
        growth_days=10,
    )

    return {
        "weight": weight,
        "health_status": health_status,
        "recommendation": recommendation,
    }

def display_results(results):
    """Render prediction results in Streamlit."""
    st.success(f"**Predicted Weight:** {results['weight']:.2f} grams")
    st.info(f"**Health Status:** {results['health_status']}")

    rec = results["recommendation"]
    if isinstance(rec, dict):
        st.subheader("Feed & Protein Recommendation")
        st.json(rec)
    else:
        st.info(rec)

def pixels_to_cm(pixel_length, pixel_per_cm, user_distance, calibration_distance=50.0):
    """
    Convert pixel length to cm.
    Assumes `pixel_per_cm` was calibrated at `calibration_distance` (default 50 cm).
    Scales linearly if the actual distance differs.
    """
    return pixel_length / pixel_per_cm * (user_distance / calibration_distance)

# ─── Streamlit UI ───
st.title(" Fish Weight Predictor + Health Classifier")

mode = st.radio(
    "Choose Input Mode:",
    ["Manual Input", "Image Input"],
    horizontal=True,
)

# ═══════════════════════════════════════════════════════
# MANUAL INPUT
# ═══════════════════════════════════════════════════════
if mode == "Manual Input":
    with st.form("manual_form"):
        col1, col2 = st.columns(2)

        with col1:
            species = st.selectbox("Select Fish Species", species_list)
            length1 = st.number_input("Length1 (cm)", min_value=0.0, format="%.2f")
            length2 = st.number_input("Length2 (cm)", min_value=0.0, format="%.2f")
            length3 = st.number_input("Length3 (cm)", min_value=0.0, format="%.2f")

        with col2:
            height = st.number_input("Height (cm)", min_value=0.0, format="%.2f")
            width = st.number_input("Width (cm)", min_value=0.0, format="%.2f")
            temp = st.number_input("Water Temperature (°C)", min_value=0.0, value=20.0, format="%.1f")

        submitted = st.form_submit_button("Predict Weight, Health & Feed Recommendation")

    if submitted:
        # Basic validation
        if any(v <= 0 for v in [length1, length2, length3, height, width]):
            st.error("All measurements must be greater than 0.")
            st.stop()

        with st.spinner("Running predictions..."):
            try:
                results = predict_all(length1, length2, length3, height, width, species, temp)
                display_results(results)
            except Exception as e:
                st.error(f"Prediction error: {e}")

# ═══════════════════════════════════════════════════════
# IMAGE INPUT
# ═══════════════════════════════════════════════════════
elif mode == "Image Input":
    if not yolo_model:
        st.error("YOLO model not loaded — cannot process images.")
        st.stop()

    os.makedirs(IMAGE_FOLDER, exist_ok=True)
    image_files = [
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not image_files:
        st.error(f"No images found in `{IMAGE_FOLDER}`. Please add fish images there.")
        st.stop()

    selected_image = st.selectbox("Choose a sample image", image_files)
    img_path = os.path.join(IMAGE_FOLDER, selected_image)
    img = Image.open(img_path)

    st.image(img, caption=f"Selected: {selected_image}", use_container_width=True)

    with st.form("image_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            user_distance = st.number_input(
                "Camera Distance (cm)",
                min_value=1.0,
                value=50.0,
                help="Distance from camera to fish when photo was taken.",
            )
        with col2:
            pixel_per_cm = st.number_input(
                "Pixels per cm at calibration distance",
                min_value=0.1,
                value=5.0,
                format="%.2f",
                help=f"Calibrated at 50 cm. Adjusts automatically for other distances.",
            )
        with col3:
            temp = st.number_input("Water Temperature (°C)", min_value=0.0, value=20.0, format="%.1f")

        species = st.selectbox("Select Fish Species", species_list)
        submitted = st.form_submit_button("Predict Weight, Health & Feed Recommendation")

    if submitted:
        with st.spinner("Detecting fish measurements..."):
            img_array = np.array(img)  # RGB
            results_yolo = yolo_model.predict(source=img_array, imgsz=640, conf=0.1, verbose=False)
            det = results_yolo[0]
            names = det.names

            extracted_data = {}
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)  # cv2 needs BGR

            for box in det.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = names[cls_id]

                if label not in {"l1", "l2", "l3", "w"}:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Draw on BGR image
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    img_bgr,
                    f"{label} ({conf:.2f})",
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                pixel_length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                length_cm = pixels_to_cm(pixel_length, pixel_per_cm, user_distance)
                extracted_data[label] = round(length_cm, 2)

            # Convert annotated image back to RGB for Streamlit
            img_annotated = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Extract values (0 if not detected)
        length1 = extracted_data.get("l1", 0.0)
        length2 = extracted_data.get("l2", 0.0)
        length3 = extracted_data.get("l3", 0.0)
        height = extracted_data.get("w", 0.0)      # YOLO label "w" maps to height
        width = 0.35 * height if height > 0 else 0.0  # empirical estimate

        # Show extracted data
        st.subheader(" Extracted Measurements")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.json({
                "Length1": length1,
                "Length2": length2,
                "Length3": length3,
                "Height (from 'w')": height,
                "Estimated Width": round(width, 2),
            })
        with m_col2:
            st.image(img_annotated, caption="YOLO Detections", use_container_width=True)

        # Debug expander
        with st.expander("Raw YOLO Detections"):
            for box in det.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                st.write(f"Detected: `{names[cls_id]}` | Confidence: `{conf:.2f}`")

        # Validation
        missing = [k for k in ["l1", "l2", "l3", "w"] if extracted_data.get(k, 0) <= 0]
        if missing:
            st.warning(f"Missing or zero detections for: {', '.join(missing)}. Predictions may be unreliable.")

        with st.spinner("Running predictions..."):
            try:
                results = predict_all(length1, length2, length3, height, width, species, temp)
                display_results(results)
            except Exception as e:
                st.error(f"Prediction error: {e}")
