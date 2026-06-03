import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import pandas as pd
import time

# Load Model
model = tf.keras.models.load_model("advanced_flower_model.h5")

# Flower Classes
classes = [
    "Daisy 🌼",
    "Dandelion 🌿",
    "Rose 🌹",
    "Sunflower 🌻",
    "Tulip 🌷"
]

# Page Config
st.set_page_config(
    page_title="AI Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# CSS
st.markdown("""
<style>

/* Hide Streamlit Menu */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Background */
.stApp {
    background: linear-gradient(
        135deg,
        #020617,
        #0f172a,
        #1e293b,
        #312e81
    );
    color: white;
}

/* Main Container */
.block-container {
    padding-top: 2rem;
    padding-left: 4rem;
    padding-right: 4rem;
}

/* Title */
.hero-title {
    text-align: center;
    font-size: 65px;
    font-weight: bold;
    color: white;
    text-shadow: 0px 0px 25px #ff4ecd;
}

/* Subtitle */
.hero-subtitle {
    text-align: center;
    font-size: 24px;
    color: #d1d5db;
    margin-bottom: 40px;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 25px;
    backdrop-filter: blur(15px);
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0px 8px 32px rgba(0,0,0,0.3);
}

/* Metrics */
.metric-card {
    background: rgba(255,255,255,0.07);
    padding: 20px;
    border-radius: 20px;
    text-align: center;
}

/* Metric Text */
.metric-number {
    font-size: 35px;
    font-weight: bold;
    color: #ff4ecd;
}

.metric-label {
    color: #d1d5db;
}

/* File Uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 20px;
    border: 2px dashed #ff4ecd;
}

/* Button */
.stButton>button {
    background: linear-gradient(
        to right,
        #ff4ecd,
        #7c3aed
    );
    color: white;
    border-radius: 15px;
    height: 3.5em;
    border: none;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# HERO SECTION
st.markdown("""
<div class='hero-title'>
🌸 AI Flower Classification
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='hero-subtitle'>
Deep Learning Flower Recognition System 🚀
</div>
""", unsafe_allow_html=True)

# METRICS
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class='metric-card'>
        <div class='metric-number'>95%</div>
        <div class='metric-label'>Model Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='metric-card'>
        <div class='metric-number'>5</div>
        <div class='metric-label'>Flower Categories</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='metric-card'>
        <div class='metric-number'>AI</div>
        <div class='metric-label'>Powered by MobileNetV2</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Upload
uploaded_file = st.file_uploader(
    "📤 Upload Flower Image",
    type=["jpg", "jpeg", "png"]
)

# Prediction
if uploaded_file is not None:

    col1, col2 = st.columns([1,1])

    with col1:

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        img = Image.open(uploaded_file)

        st.image(
            img,
            caption="🌸 Uploaded Flower",
            use_container_width=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.subheader("🧠 AI Prediction Engine")

        # Resize Image
        img_resized = img.resize((224,224))

        # Convert Image
        img_array = image.img_to_array(img_resized)

        # Expand Dimensions
        img_array = np.expand_dims(img_array, axis=0)

        # Normalize
        img_array = img_array / 255.0

        # Progress Bar
        progress = st.progress(0)

        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)

        # Prediction
        prediction = model.predict(img_array)

        predicted_class = classes[np.argmax(prediction)]

        confidence = np.max(prediction) * 100

        # Results
        st.success(f"🌸 Predicted Flower: {predicted_class}")

        st.info(f"🎯 Confidence Score: {confidence:.2f}%")

        # DataFrame
        prediction_df = pd.DataFrame({
            "Flower": classes,
            "Confidence": prediction[0] * 100
        })

        prediction_df = prediction_df.sort_values(
            by="Confidence",
            ascending=False
        )

        st.subheader("📊 Prediction Analysis")

        st.dataframe(
            prediction_df,
            use_container_width=True
        )

        st.subheader("📈 Confidence Chart")

        st.bar_chart(
            prediction_df.set_index("Flower")
        )

        st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center;color:#d1d5db;font-size:18px'>
Made with ❤️ using TensorFlow, Deep Learning & Streamlit
</div>
""", unsafe_allow_html=True)
st.balloons()
flower_info = {
    "Rose 🌹": {
        "Scientific Name": "Rosa",
        "Uses": "Perfume, Decoration",
        "Color": "Red/Pink"
    }
}