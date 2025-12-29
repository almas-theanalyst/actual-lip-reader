# app.py

import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import tensorflow as tf
from googletrans import Translator, LANGUAGES

# --- IMPORT YOUR CUSTOM MODULES ---
from modelutil import load_model
from utils import num_to_char

# --- CONFIGURATION ---
SEQUENCE_LENGTH = 75
IMAGE_WIDTH = 140
IMAGE_HEIGHT = 46

# --- PERFORMANCE OPTIMIZATIONS ---
PREDICTION_INTERVAL = 15  # Predict every 15 frames
FRAME_RESIZE_WIDTH = 480  # Resize webcam frame

# --- GLOBAL VARIABLES ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)


# --- CORE FUNCTIONS ---

@st.cache_resource
def initialize_lip_reader():
    st.info("Loading Lip Reading Model...")
    try:
        model = load_model()
        st.success("Lip Reading Model loaded successfully.")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def extract_mouth_roi(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if not results.multi_face_landmarks:
        return None, None

    landmarks = results.multi_face_landmarks[0].landmark
    mouth_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
                     308]
    mouth_points = np.array(
        [(landmarks[i].x * frame.shape[1], landmarks[i].y * frame.shape[0]) for i in mouth_indices]).astype(int)
    x, y, w, h = cv2.boundingRect(mouth_points)
    pad = 10
    mouth_roi = frame[y - pad:y + h + pad, x - pad:x + w + pad]
    return mouth_roi, (x - pad, y - pad, w + 2 * pad, h + 2 * pad)


def preprocess_sequence(sequence):
    frames = [tf.convert_to_tensor(frame) for frame in sequence]
    frames_gray = [tf.image.rgb_to_grayscale(frame) for frame in frames]
    frames_float = [tf.cast(frame, tf.float32) for frame in frames_gray]
    mean = tf.math.reduce_mean(frames_float)
    std = tf.math.reduce_std(frames_float)
    standardized_frames = (frames_float - mean) / std
    return standardized_frames


def predict_from_sequence(sequence, lip_reader_model):
    if lip_reader_model is None: return "MODEL NOT LOADED"

    processed_sequence = preprocess_sequence(sequence)
    model_input = tf.expand_dims(processed_sequence, axis=0)
    yhat = lip_reader_model.predict(model_input, verbose=0)
    decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75], greedy=True)[0][0].numpy()
    predicted_text = tf.strings.reduce_join(num_to_char(decoded)).numpy().decode('utf-8')
    return predicted_text


# --- STEP 4: TRANSLATION CORE (CORRECTED TO BE SYNCHRONOUS) ---
def translate_text(text, target_lang_code):
    try:
        translator = Translator()
        if text and text.strip():
            # Removed 'await' because the library is synchronous
            translation = translator.translate(text, dest=target_lang_code)
            return translation.text
        return ""
    except Exception as e:
        return f"Translation Error: {e}"


# --- MAIN STREAMLIT APPLICATION ---
def main():
    st.set_page_config(page_title="Lip Reading Translator", layout="wide")
    st.title("🗣️ Real-Time Lip Reading and Translation")

    lip_reader_model = initialize_lip_reader()

    with st.sidebar:
        st.header("Translation Options")
        lang_names = list(LANGUAGES.values())
        target_lang_name = st.selectbox("Select Target Language:", lang_names, index=lang_names.index('spanish'))
        lang_code_map = {v: k for k, v in LANGUAGES.items()}
        target_lang_code = lang_code_map[target_lang_name]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Live Video Feed")
        video_placeholder = st.empty()
    with col2:
        st.subheader("Recognized Speech")
        recognized_text_placeholder = st.empty()
        st.subheader(f"Translated Output ({target_lang_name})")
        translated_text_placeholder = st.empty()

    frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Error: Could not open webcam.")
        return

    st.info("Webcam started. Performance has been optimized.")

    frame_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        h, w, _ = frame.shape
        aspect_ratio = h / w
        new_w = FRAME_RESIZE_WIDTH
        new_h = int(new_w * aspect_ratio)
        resized_frame = cv2.resize(frame, (new_w, new_h))

        display_frame = resized_frame.copy()
        mouth_roi, coords = extract_mouth_roi(resized_frame)

        if mouth_roi is not None and mouth_roi.size > 0:
            x, y, w, h = coords
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            processed_roi = cv2.resize(mouth_roi, (IMAGE_WIDTH, IMAGE_HEIGHT))
            frame_buffer.append(processed_roi)

            if len(frame_buffer) == SEQUENCE_LENGTH and frame_counter % PREDICTION_INTERVAL == 0:
                current_recognized_text = predict_from_sequence(list(frame_buffer), lip_reader_model)
                recognized_text_placeholder.markdown(f"### `{current_recognized_text}`")

                # Removed 'asyncio.run()' and called the function directly
                translated_text = translate_text(current_recognized_text, target_lang_code)
                translated_text_placeholder.markdown(f"## **{translated_text}**")

        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        frame_counter += 1


if __name__ == '__main__':
    main()