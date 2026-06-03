import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import pandas as pd

# Load Model
model = tf.keras.models.load_model('advanced_flower_model.h5')

# Flower Classes
classes = ['Daisy 🌼', 'Dandelion 🌿', 'Rose 🌹', 'Sunflower 🌻', 'Tulip 🌷']

# Streamlit Config
st.set_page_config(
    page_title='AI Flower Classification',
    page_icon='🌸',
    layout='wide'
)

# Custom CSS
st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #141E30, #243B55);
    color: white;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #FFB6C1;
}

.card {
    background-color: rgba(255,255,255,0.1);
    padding: 20px;
    border-radius: 20px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="title">🌸 AI Flower Classification System</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header('Project Information')
st.sidebar.write('Deep Learning Flower Classification using MobileNetV2')

# Upload Image
# Upload Image
uploaded_file = st.file_uploader(
    'Upload Flower Image',
    type=['jpg', 'jpeg', 'png']
)

# Check File
if uploaded_file is not None:

    # Open Image
    img = Image.open(uploaded_file)

    # Display Image
    st.image(img, caption='Uploaded Image', use_container_width=True)

    # Resize Image
    img_resized = img.resize((224,224))

    # Convert Image to Array
    img_array = image.img_to_array(img_resized)

    # Expand Dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Normalize
    img_array = img_array / 255.0

    # Prediction
    prediction = model.predict(img_array)

    predicted_class = classes[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    st.success(f'Predicted Flower: {predicted_class}')
    st.info(f'Confidence: {confidence:.2f}%')

    # Preprocess Image
    # Resize Image
img_resized = img.resize((224,224))

# Convert Image to Array
img_array = image.img_to_array(img_resized)

# Expand Dimensions
img_array = np.expand_dims(img_array, axis=0)

# Normalize
img_array = img_array / 255.0