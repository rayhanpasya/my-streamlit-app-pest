import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# --- CONFIG ---
IMG_SIZE = 224
threshold = 0.5  # batas keyakinan minimal

# --- KELAS HAMA ---
class_names = [
    'belalang', 
    'kumbang', 
    'kutu_daun', 
    'lalat_gergaji', 
    'nyamuk', 
    'penggerek_batang', 
    'tungau', 
    'ulat_grayak', 
    'ulat_penggerek'
]

# --- LOAD MODEL ---
@st.cache_resource
def load_pest_model():
    model = load_model('pest_model.h5')
    return model

model = load_pest_model()

# --- STREAMLIT UI ---
st.title("🐛 Klasifikasi Hama Serangga Tanaman Pertanian (MobileNetV2)")

uploaded_file = st.file_uploader(
    "Upload gambar hama serangga (JPG/PNG):", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="🖼️ Gambar yang diunggah", use_container_width=True)
    
    # Load gambar pakai PIL → pastikan format aman
    pil_img = Image.open(uploaded_file).convert("RGB")
    pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE))
    
    img_array = np.array(pil_img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)
    confidence = float(np.max(prediction))
    predicted_class = class_names[int(np.argmax(prediction))]

    if confidence >= threshold:
        st.success(f"🔍 **Prediksi:** {predicted_class}")
        st.info(f"📈 Tingkat keyakinan: {confidence:.2%}")
    else:
        st.warning("Model tidak yakin dengan prediksi. Coba gambar lain atau periksa kualitas gambar.")
