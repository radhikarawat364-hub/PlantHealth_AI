
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import io
import zipfile
from datetime import datetime

# =====================================
# 1. PAGE SETTINGS
# =====================================

st.set_page_config(
    page_title="PlantCare | Plant Disease Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# 2. MODERN GREEN WEBSITE DESIGN
# =====================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: linear-gradient(
            180deg, #f4faf5 0%, #ffffff 50%, #f5faf6 100%
        );
        color: #183b2a;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 250, 245, 0.85);
    }

    [data-testid="stSidebar"] {
        background: #123d2a;
    }

    [data-testid="stSidebar"] * {
        color: #f3fff6 !important;
    }

    .brand {
        color: #176b3a;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 0.4rem;
    }

    .hero {
        background: linear-gradient(
            115deg, #123d2a 0%, #176b3a 58%, #269653 100%
        );
        padding: 2.4rem 2.5rem;
        border-radius: 24px;
        color: white;
        margin: 0.5rem 0 1.5rem 0;
        box-shadow: 0 12px 30px rgba(18, 61, 42, 0.13);
    }

    .hero h1 {
        color: white !important;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 0.7rem 0;
    }

    .hero p {
        color: #e1f4e6 !important;
        font-size: 1.05rem;
        max-width: 720px;
        margin: 0;
    }

    .section-title {
        color: #174b30;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 1.1rem 0 0.7rem 0;
    }

    .soft-card {
        background: white;
        border: 1px solid #dceee1;
        border-radius: 18px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 5px 18px rgba(22, 75, 48, 0.055);
        margin-bottom: 1rem;
    }

    .result-card {
        background: #edf8ef;
        border: 1px solid #cde9d3;
        border-radius: 18px;
        padding: 1.25rem;
        margin: 0.6rem 0 1rem 0;
    }

    .small-label {
        color: #527461;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }

    .result-name {
        color: #14532d;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 0.35rem;
    }

    .tip-card {
        background: #f4faf5;
        border-left: 4px solid #299653;
        padding: 0.9rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0 1rem 0;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #176b3a, #269653);
        color: white;
        border: 0;
        border-radius: 11px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        min-height: 2.8rem;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background: #104d2b;
        color: white;
        border: 0;
        transform: translateY(-1px);
    }

    div.stDownloadButton > button {
        background: #e7f5ea;
        color: #14532d;
        border: 1px solid #b9dfc2;
        border-radius: 11px;
        font-weight: 700;
        min-height: 2.8rem;
    }

    div.stDownloadButton > button:hover {
        background: #d5eedb;
        color: #104d2b;
        border-color: #8ac99a;
    }

    [data-testid="stFileUploader"] {
        background: #f7fcf8;
        border: 1px dashed #91c9a0;
        border-radius: 14px;
        padding: 0.7rem;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #dceee1;
        border-radius: 15px;
        padding: 0.8rem 1rem;
    }

    h1, h2, h3 {
        color: #174b30;
    }

    .footer {
        text-align: center;
        color: #6d8978;
        font-size: 0.85rem;
        padding: 1.5rem 0 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# =====================================
# 3. PROJECT PATHS
# =====================================



import os
import tensorflow as tf
import streamlit as st

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# =====================================
# 2. MODEL PATH
# =====================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_mobilenet_plant.keras"
)

# =====================================
# 3. LOAD MODEL
# =====================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    st.success("MobileNetV2 model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# =====================================
# 4. LOAD CLASS NAMES
# =====================================

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "documentation",
    "class_names.txt"
)

if not os.path.exists(CLASS_NAMES_PATH):
    st.error("class_names.txt file not found!")
    st.stop()

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = [
        line.strip()
        for line in file
        if line.strip()
    ]

# =====================================
# 5. CHECK CLASS COUNT
# =====================================

if len(class_names) != model.output_shape[-1]:
    st.error(
        f"Class mismatch! File has {len(class_names)} classes, "
        f"but model expects {model.output_shape[-1]}."
    )
    st.stop()

st.success(f"Successfully loaded {len(class_names)} classes!")

# =====================================
# 7. DISEASE INFORMATION
# =====================================

disease_info = {

    "Apple___Apple_scab": {
        "description": "Apple scab is a fungal disease causing dark olive-colored spots on leaves and fruit.",
        "prevention": "Remove fallen infected leaves, maintain airflow and follow recommended orchard management."
    },

    "Apple___Black_rot": {
        "description": "Black rot is a fungal disease that causes leaf spots and fruit decay.",
        "prevention": "Remove infected plant material, prune dead branches and maintain orchard cleanliness."
    },

    "Apple___Cedar_apple_rust": {
        "description": "Cedar apple rust causes yellow-orange spots on apple leaves.",
        "prevention": "Monitor leaves, remove infected plant debris where practical and follow local disease management advice."
    },

    "Apple___healthy": {
        "description": "The apple leaf is classified as healthy.",
        "prevention": "Provide sunlight, balanced watering and regular inspection."
    },

    "Blueberry___healthy": {
        "description": "The blueberry leaf is classified as healthy.",
        "prevention": "Maintain suitable soil acidity, proper watering and good growing conditions."
    },

    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "Powdery mildew creates a white powder-like coating on cherry leaves.",
        "prevention": "Improve airflow, avoid overcrowding and remove badly infected leaves."
    },

    "Cherry_(including_sour)___healthy": {
        "description": "The cherry leaf is classified as healthy.",
        "prevention": "Maintain proper watering, sunlight and regular plant inspection."
    },

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "Gray leaf spot causes rectangular gray or brown lesions on corn leaves.",
        "prevention": "Use resistant varieties, rotate crops and manage infected crop residues."
    },

    "Corn_(maize)___Common_rust_": {
        "description": "Common rust produces reddish-brown raised pustules on corn leaves.",
        "prevention": "Grow resistant varieties and monitor crops regularly."
    },

    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "Northern leaf blight causes long cigar-shaped lesions on corn leaves.",
        "prevention": "Use resistant varieties, rotate crops and manage crop residues."
    },

    "Corn_(maize)___healthy": {
        "description": "The corn leaf is classified as healthy.",
        "prevention": "Maintain balanced nutrients, proper irrigation and regular crop monitoring."
    },

    "Grape___Black_rot": {
        "description": "Black rot causes brown leaf spots and dark, shriveled grape berries.",
        "prevention": "Remove infected berries and leaves and maintain good airflow."
    },

    "Grape___Esca_(Black_Measles)": {
        "description": "Esca is a grapevine disease associated with wood-infecting fungi. It can cause leaf discoloration.",
        "prevention": "Prune carefully, protect pruning wounds where recommended and remove severely affected wood."
    },

    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "Grape leaf blight causes brown or reddish-brown spots on leaves.",
        "prevention": "Remove infected fallen leaves and maintain airflow."
    },

    "Grape___healthy": {
        "description": "The grape leaf is classified as healthy.",
        "prevention": "Maintain proper irrigation, sunlight and vineyard sanitation."
    },

    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "Citrus greening is a serious bacterial disease that can cause blotchy yellow leaves and misshapen fruit.",
        "prevention": "Monitor for citrus psyllids, use healthy planting material and consult agricultural experts if suspected."
    },

    "Peach___Bacterial_spot": {
        "description": "Bacterial spot causes small dark spots on peach leaves and fruit.",
        "prevention": "Use healthy planting material and avoid handling wet plants."
    },

    "Peach___healthy": {
        "description": "The peach leaf is classified as healthy.",
        "prevention": "Maintain proper watering, balanced nutrients and regular inspection."
    },

    "Pepper,_bell___Bacterial_spot": {
        "description": "Bacterial spot causes dark lesions on pepper leaves and may affect stems and fruit.",
        "prevention": "Use disease-free seeds, avoid overhead watering and remove infected plant material."
    },

    "Pepper,_bell___healthy": {
        "description": "The bell pepper leaf is classified as healthy.",
        "prevention": "Provide suitable sunlight, balanced watering and regular monitoring."
    },

    "Potato___Early_blight": {
        "description": "Early blight produces brown spots with concentric rings, often on older potato leaves.",
        "prevention": "Rotate crops, remove infected plant debris and avoid overhead watering."
    },

    "Potato___Late_blight": {
        "description": "Late blight causes dark, water-soaked lesions on potato leaves and can spread rapidly.",
        "prevention": "Use healthy seed potatoes, monitor crops frequently and follow local disease management advice."
    },

    "Potato___healthy": {
        "description": "The potato leaf is classified as healthy.",
        "prevention": "Maintain suitable soil moisture, balanced nutrients and regular inspection."
    },

    "Raspberry___healthy": {
        "description": "The raspberry leaf is classified as healthy.",
        "prevention": "Maintain proper watering, good airflow and remove dead plant material."
    },

    "Soybean___healthy": {
        "description": "The soybean leaf is classified as healthy.",
        "prevention": "Maintain balanced nutrients, proper irrigation and regular field monitoring."
    },

    "Squash___Powdery_mildew": {
        "description": "Powdery mildew produces white powder-like patches on squash leaves.",
        "prevention": "Improve airflow, avoid overcrowding and remove severely affected leaves."
    },

    "Strawberry___Leaf_scorch": {
        "description": "Leaf scorch causes small purple or reddish spots and browning of strawberry leaves.",
        "prevention": "Remove infected leaves, maintain airflow and avoid prolonged leaf wetness."
    },

    "Strawberry___healthy": {
        "description": "The strawberry leaf is classified as healthy.",
        "prevention": "Provide suitable sunlight, proper watering and regular inspection."
    },

    "Tomato___Bacterial_spot": {
        "description": "Bacterial spot causes small dark spots on tomato leaves and fruit.",
        "prevention": "Use healthy seeds, avoid overhead watering and remove infected plant material."
    },

    "Tomato___Early_blight": {
        "description": "Early blight causes brown spots with circular ring patterns on tomato leaves.",
        "prevention": "Remove infected leaves, rotate crops and avoid wetting foliage."
    },

    "Tomato___Late_blight": {
        "description": "Late blight causes dark, water-soaked patches on tomato leaves.",
        "prevention": "Improve airflow, avoid overhead watering and remove infected plant material."
    },

    "Tomato___Leaf_Mold": {
        "description": "Leaf mold causes yellow patches on upper leaf surfaces and mold growth underneath.",
        "prevention": "Reduce humidity, improve ventilation and avoid overhead watering."
    },

    "Tomato___Septoria_leaf_spot": {
        "description": "Septoria leaf spot causes small circular spots with pale centers and dark edges.",
        "prevention": "Remove infected leaves, maintain plant spacing and avoid splashing water onto foliage."
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Two-spotted spider mites cause yellow stippling, leaf discoloration and sometimes fine webbing.",
        "prevention": "Inspect the undersides of leaves and use locally recommended integrated pest management."
    },

    "Tomato___Target_Spot": {
        "description": "Target spot produces brown lesions with concentric rings on tomato leaves.",
        "prevention": "Improve airflow, remove infected plant debris and avoid prolonged leaf wetness."
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "This viral disease can cause upward leaf curling, yellowing and stunted growth.",
        "prevention": "Monitor whiteflies, use healthy seedlings and remove infected plants according to local guidance."
    },

    "Tomato___Tomato_mosaic_virus": {
        "description": "Tomato mosaic virus can cause mottled leaf coloring and distorted leaves.",
        "prevention": "Disinfect tools, use healthy seeds and remove infected plants according to local guidance."
    },

    "Tomato___healthy": {
        "description": "The tomato leaf is classified as healthy, with no target disease symptoms detected.",
        "prevention": "Maintain proper watering, sunlight, good spacing and regular inspection."
    }
}


# =====================================
# 8. SIDEBAR NAVIGATION
# =====================================

with st.sidebar:

    st.markdown("## 🌿 PlantCare")

    st.caption("Plant health assistant")

    page = st.radio(
        "NAVIGATION",
        ["🏠 Home", "ℹ️ About Project"]
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Model:** MobileNetV2")
    st.write("**Image Size:** 128 × 128")
    st.write("**Classes:** 38")

    st.markdown("---")

    st.caption(
        "Educational predictions only. "
        "Verify suspected disease with a local agricultural expert."
    )


# =====================================
# 9. WEBSITE HEADER
# =====================================

st.markdown(
    '<div class="brand">🌿 PLANTCARE / SMART PLANT HEALTH</div>',
    unsafe_allow_html=True
)


# =====================================
# 10. HOME PAGE
# =====================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>Healthy plants start with early detection.</h1>
        <p>
        Upload a clear photo of a plant leaf and let PlantCare
        analyse it. View the model's prediction, learn about
        the condition, and explore practical prevention guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">🔎 Analyse a plant leaf</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Choose a JPG or PNG image. "
        "For best results, use a clear photo with the leaf in focus."
    )

    left_col, right_col = st.columns(
        [1, 1.15],
        gap="large"
    )

    # =================================
    # LEFT SIDE - IMAGE UPLOAD
    # =================================

    with left_col:

        st.markdown("""
        <div class="soft-card">
            <h3>📤 Upload Leaf Image</h3>
            <p style="color:#64816f;">
            Select an image from your device.
            </p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"],
            key="leaf_uploader",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            try:

                image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                st.image(
                    image,
                    caption="Your Uploaded Leaf Image",
                    use_container_width=True
                )

                if st.button(
                    "🌱 Detect Plant Condition",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Analysing the leaf image..."
                    ):

                        # Preprocessing
                        resized_image = image.resize(
                            (128, 128)
                        )

                        img_array = np.array(
                            resized_image
                        ).astype("float32")

                        img_array = np.expand_dims(
                            img_array,
                            axis=0
                        )

                        # Prediction
                        predictions = model.predict(
                            img_array,
                            verbose=0
                        )

                        predicted_index = int(
                            np.argmax(predictions[0])
                        )

                        predicted_class = class_names[
                            predicted_index
                        ]

                        confidence = float(
                            predictions[0][predicted_index]
                        ) * 100

                        top_indices = np.argsort(
                            predictions[0]
                        )[-3:][::-1]

                        # Save result in session state
                        st.session_state["plant_result"] = {
                            "image_bytes": image_bytes,
                            "file_name": uploaded_file.name,
                            "predictions": predictions[0].tolist(),
                            "predicted_class": predicted_class,
                            "confidence": confidence,
                            "top_indices": top_indices.tolist()
                        }

            except Exception as error:

                st.error(
                    f"Could not open this image. "
                    f"Please try another JPG or PNG file. "
                    f"Details: {error}"
                )

        else:

            st.info(
                "Your uploaded image preview will appear here."
            )


    # =================================
    # RIGHT SIDE - PREDICTION RESULT
    # =================================

    with right_col:

        result = st.session_state.get(
            "plant_result"
        )

        if (
            result
            and uploaded_file is not None
            and result["image_bytes"] == uploaded_file.getvalue()
        ):

            predicted_class = result["predicted_class"]

            confidence = result["confidence"]

            info = disease_info.get(
                predicted_class
            )

            display_name = predicted_class.replace(
                "___", " — "
            ).replace("_", " ")

            st.markdown(
                '<div class="section-title">📋 Analysis Result</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="result-card">
                <div class="small-label">Predicted Class</div>
                <div class="result-name">{display_name}</div>
            </div>
            """, unsafe_allow_html=True)

            # Metrics
            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

            with metric_col2:

                status = (
                    "Healthy Class"
                    if predicted_class.endswith("___healthy")
                    else "Disease Class"
                )

                st.metric(
                    "Classification",
                    status
                )

            # Healthy / disease message
            if predicted_class.endswith("___healthy"):

                st.success(
                    "🌱 The model classified this leaf as healthy."
                )

            else:

                st.warning(
                    "The model detected a possible disease. "
                    "Please verify the result."
                )

            # Description
            st.markdown(
                '<div class="section-title">🌿 About This Result</div>',
                unsafe_allow_html=True
            )

            if info:

                st.markdown("**Disease Description**")

                st.write(
                    info["description"]
                )

                st.markdown("**Prevention and Care**")

                st.markdown(
                    f'<div class="tip-card">{info["prevention"]}</div>',
                    unsafe_allow_html=True
                )

            else:

                st.info(
                    "Description is not available for this class."
                )

            # Top 3 predictions
            st.markdown(
                '<div class="section-title">📊 Top 3 Predictions</div>',
                unsafe_allow_html=True
            )

            prediction_values = np.array(
                result["predictions"]
            )

            for index in result["top_indices"]:

                name = class_names[index].replace(
                    "___", " — "
                ).replace("_", " ")

                score = float(
                    prediction_values[index]
                ) * 100

                st.write(
                    f"**{name}** · {score:.2f}%"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            # =================================
            # DOWNLOAD REPORT
            # =================================

            st.markdown(
                '<div class="section-title">📄 Download Report</div>',
                unsafe_allow_html=True
            )

            description = (
                info["description"]
                if info
                else "Description not available."
            )

            prevention = (
                info["prevention"]
                if info
                else "Prevention information not available."
            )

            report_text = f"""
PLANT DISEASE DETECTION REPORT
========================================

Date: {datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

Uploaded Image: {result["file_name"]}

Predicted Class: {display_name}

Confidence: {confidence:.2f}%

DISEASE DESCRIPTION
----------------------------------------
{description}

PREVENTION AND CARE
----------------------------------------
{prevention}

TOP 3 PREDICTIONS
----------------------------------------
"""

            for index in result["top_indices"]:

                name = class_names[index].replace(
                    "___", " — "
                ).replace("_", " ")

                score = float(
                    prediction_values[index]
                ) * 100

                report_text += (
                    f"\n{name}: {score:.2f}%"
                )

            # Create ZIP file
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(
                zip_buffer,
                "w",
                zipfile.ZIP_DEFLATED
            ) as zip_file:

                zip_file.writestr(
                    "prediction_report.txt",
                    report_text
                )

                safe_image_name = os.path.basename(
                    result["file_name"]
                )

                zip_file.writestr(
                    safe_image_name,
                    result["image_bytes"]
                )

            zip_buffer.seek(0)

            st.download_button(
                label="📥 Download Complete Report",
                data=zip_buffer.getvalue(),
                file_name="PlantCare_Prediction_Report.zip",
                mime="application/zip",
                use_container_width=True
            )

            st.caption(
                "Model predictions are estimates, "
                "not confirmed plant diagnoses."
            )

        else:

            st.markdown("""
            <div class="soft-card">
                <h3>✨ Your Result Will Appear Here</h3>

                <p style="color:#64816f;">
                After uploading a leaf image and selecting
                Detect Plant Condition, your prediction
                and disease information will appear here.
                </p>

                <p>🌱 <b>Step 1:</b> Upload a leaf image</p>

                <p>🔍 <b>Step 2:</b> Detect plant condition</p>

                <p>📋 <b>Step 3:</b> Review and download report</p>
            </div>
            """, unsafe_allow_html=True)


# =====================================
# 11. ABOUT PROJECT PAGE
# =====================================

elif page == "ℹ️ About Project":

    st.markdown("""
    <div class="hero">
        <h1>About PlantCare</h1>

        <p>
        A student machine-learning project that classifies
        plant leaf images into one of 38 PlantVillage categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    about1, about2 = st.columns(2)

    with about1:

        st.markdown("""
        <div class="soft-card">
            <h3>🎯 Project Objective</h3>

            <p>
            Help users explore a possible plant leaf condition
            from an uploaded image and provide simple
            educational information about the predicted class.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with about2:

        st.markdown("""
        <div class="soft-card">
            <h3>🧠 Model Details</h3>

            <p><b>Architecture:</b> MobileNetV2 transfer learning</p>

            <p><b>Input Size:</b> 128 × 128 RGB image</p>

            <p><b>Output:</b> 38 classes</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### ⚙️ How It Works")

    st.write(
        "1. The user uploads a plant leaf image."
    )

    st.write(
        "2. The image is converted to RGB and resized to 128 × 128 pixels."
    )

    st.write(
        "3. The trained MobileNetV2 model predicts class probabilities."
    )

    st.write(
        "4. The app displays the highest-scoring class and related information."
    )

    st.write(
        "5. The user can download a report containing the prediction and uploaded image."
    )

    st.info(
        "The model was trained on PlantVillage images. "
        "Real-world photos can differ in lighting, background, "
        "camera quality and disease appearance. Do not use "
        "the prediction alone to make crop-treatment decisions."
    )


# =====================================
# 12. FOOTER
# =====================================

st.markdown("""
<div class="footer">
    🌿 PlantCare · Plant Disease Detection
    · Built with Streamlit and MobileNetV2
</div>
""", unsafe_allow_html=True)
