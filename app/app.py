# app/app.py
import os
import json
import random
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# --- Page config (must be called before other Streamlit commands) ---
st.set_page_config(page_title="🍏 Fruit Disease Classifier 🍂", layout="wide")

# --- Small CSS fallback to make block-container truly full-width in some Streamlit versions ---
st.markdown(
    """
    <style>
      .reportview-container .main .block-container{
        max-width:100% !important;
        padding-left:1rem;
        padding-right:1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Project paths (works when app.py is inside app/ folder) ---
# If __file__ is not available (e.g. interactive), fallback to cwd
if "__file__" in globals():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    BASE_DIR = os.path.abspath(".")

CLASS_NAMES_PATH = os.path.join(BASE_DIR, "artifacts", "class_names.json")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "checkpoints", "best_model.keras")

# --- Try loading class names & model; show friendly messages in GUI if something fails ---
model = None
class_names = None
errors = []

try:
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
except Exception as e:
    errors.append(f"Could not load class names from:\n  {CLASS_NAMES_PATH}\n  Error: {e}")

try:
    model = load_model(BEST_MODEL_PATH)
except Exception as e:
    errors.append(f"Could not load model from:\n  {BEST_MODEL_PATH}\n  Error: {e}")

# --- Show any startup errors in the sidebar and a visible warning in the main UI ---
if errors:
    st.sidebar.error("Startup issues detected — see messages below")
    for err in errors:
        st.sidebar.write(err)
    st.warning(
        "Model or class-names failed to load. Predictions will be disabled until the files are placed at the paths shown in the sidebar."
    )



# --- Helper functions ---
def predict(img: Image.Image):
    """Return predicted class, confidence and top-k dict."""
    if model is None or class_names is None:
        raise RuntimeError("Model or class names not loaded.")
    img = img.resize((224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)[0]
    top_idx = int(np.argmax(preds))
    predicted_class = class_names[top_idx]
    confidence = float(preds[top_idx])

    top_k = preds.argsort()[-3:][::-1]
    top_classes = [class_names[int(i)] for i in top_k]
    top_probs = [float(preds[int(i)]) for i in top_k]

    return predicted_class, confidence, dict(zip(top_classes, top_probs))


def random_fact():
    facts = [
        "🍎 Apples float in water because they are 25% air!",
        "🍌 Bananas are berries, but strawberries are not!",
        "🍍 Pineapples take about 2 years to grow!",
        "🍊 Oranges were originally green, not orange!",
        "🍉 Watermelon is 92% water!",
    ]
    return random.choice(facts)


def quiz(img: Image.Image):
    if model is None or class_names is None:
        raise RuntimeError("Model or class names not loaded.")
    img_resized = img.resize((224, 224))
    arr = image.img_to_array(img_resized)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)[0]
    answer = class_names[int(np.argmax(preds))]
    return answer


# --- Streamlit layout ---
st.title("🍏 Fruit Disease Classifier 🍂")
st.markdown("Upload an image to detect plant/fruit diseases using a trained EffiecientNet CNN model.")

tab1, tab2, tab3 = st.tabs(["🔮 Disease Prediction", "📊 Fun Facts", "❓ Disease Quiz"])

# Tab 1: Prediction
with tab1:
    st.header("🔮 Prediction")
    uploaded_file = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns([1, 1])
        with col1:
            # use_container_width=True replaces deprecated use_column_width
            st.image(img, caption="Uploaded image", use_container_width=True)
        with col2:
            if model is None or class_names is None:
                st.error("Model or class names not loaded — prediction disabled.")
            else:
                if st.button("Predict Fruit 🍎"):
                    with st.spinner("Predicting..."):
                        try:
                            predicted_class, confidence, topk = predict(img)
                            st.success(f"**Predicted Disease/Class:** {predicted_class}")
                            st.write(f"**Confidence:** {confidence:.2f}")
                            st.write("**Top-K Results:**")
                            st.json(topk)
                        except Exception as e:
                            st.error(f"Prediction failed: {e}")

# Tab 2: Fun Facts
with tab2:
    st.header("📊 Fun Facts")
    if st.button("Show me a Fruit Fact 🍍"):
        st.info(random_fact())

# Tab 3: Quiz
with tab3:
    st.header("❓ Fruit Quiz")
    quiz_file = st.file_uploader("Upload an image for the quiz", type=["jpg", "jpeg", "png"], key="quiz_uploader")
    if quiz_file is not None:
        quiz_img = Image.open(quiz_file).convert("RGB")
        st.image(quiz_img, caption="Guess the fruit disease!", use_container_width=True)
        if st.button("Reveal Answer"):
            if model is None or class_names is None:
                st.error("Model or class names not loaded — quiz disabled.")
            else:
                answer = quiz(quiz_img)
                st.success(f"The correct fruit disease is: {answer}")

# Footer / run instructions
st.sidebar.markdown("---")
st.sidebar.write("Run this app with: `streamlit run app/app.py` (from project root)")

