import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image


st.set_page_config(page_title="🧯 Fire Extinguisher Chat", layout="centered")


st.sidebar.title("⚙️ Control Panel")

theme_mode = st.sidebar.radio("🎨 Theme", ["Dark", "Light"], index=0)
threshold = st.sidebar.slider("🔎 Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
st.sidebar.write("---")
st.sidebar.subheader("📘 About This App")
st.sidebar.markdown("""
This app uses a **Convolutional Neural Network (CNN)**  
to classify whether an image **contains a Fire Extinguisher** 🧯 or not.  

- Upload any image  
- The model predicts its category  
- Built using **TensorFlow + Streamlit**
""")
st.sidebar.write("---")
st.sidebar.markdown("👨‍💻 Developed by **Ritwin A.S** | VIT")


if theme_mode == "Dark":
    bg_color = "#1E283B"
    user_bubble = "#1A1D23"
    bot_bubble = "#21262D"
    text_color = "#D9CDCD"
else:
    bg_color = "#948080"
    user_bubble = "#F8F6F6"
    bot_bubble = "#DADADA"
    text_color = "#222222"

st.markdown(f"""
    <style>
    body {{
        background-color: {bg_color};
        color: {text_color};
    }}
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    .chat-bubble-user {{
        background-color: {user_bubble};
        padding: 1em;
        border-radius: 12px;
        margin-bottom: 1em;
        border: 1px solid #2C2F36;
        text-align: right;
        color: {text_color};
    }}
    .chat-bubble-bot {{
        background-color: {bot_bubble};
        padding: 1em;
        border-radius: 12px;
        margin-bottom: 1em;
        border: 1px solid #2C2F36;
        color: {text_color};
    }}
    .stButton>button {{
        color: {text_color};
        background-color: #2C2F36;
        border-radius: 8px;
        border: 1px solid #565656;
        padding: 0.4em 1em;
    }}
    footer {{visibility: hidden;}}
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("fire_extinguisher_model.h5")
    return model

model = load_model()


st.markdown("<h1 style='text-align:center;'>🧯 Fire Extinguisher Detection Chat</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Upload an image  </p>", unsafe_allow_html=True)

chat_placeholder = st.container()


uploaded_file = st.file_uploader("📎 Upload an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with chat_placeholder:
        # User bubble
        st.markdown("<div class='chat-bubble-user'>User: Here’s an image for analysis </div>", unsafe_allow_html=True)

        # Display uploaded image
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_container_width=True, output_format="PNG")

        # Preprocess
        img_resized = img.resize((64, 64))
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        result = model.predict(img_array)
        prob = float(result[0][0])

        

        # Classification logic using sidebar threshold
        if prob >= threshold:
            st.markdown(f"""
                <div class='chat-bubble-bot'>
                    ✅ I’m **{prob*100:.2f}%** confident this image shows a **Fire Extinguisher**.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='chat-bubble-bot'>
                    🚫 I’m **{(1 - prob)*100:.2f}%** confident this image does **not** contain a Fire Extinguisher.
                </div>
            """, unsafe_allow_html=True)

        # Debug info
        with st.expander("🧩 Debug Info"):
            st.write(f"Raw prediction value: {result}")
            st.write(f"Processed image shape: {img_array.shape}")
            st.write(f"Confidence threshold used: {threshold}")

else:
    st.markdown("<div class='chat-bubble-bot'> Hello there! Upload an image and I’ll analyze it for you.</div>", unsafe_allow_html=True)






