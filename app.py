import io
import pickle
import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper
from Orange.data import Domain, Table
from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel


# 1. MODEL LOCATION
FOLDER = Path(__file__).resolve().parent
MODEL_PATH = FOLDER / "PlantCare_SVM.pkcls"


# 2. LOAD TRAINED SVM
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find the trained model: {MODEL_PATH.name}. "
            "Make sure it is in the same folder as app.py."
        )

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


# 3. LOAD ORANGE'S ORIGINAL SQUEEZENET WRAPPER DIRECTLY
# This avoids importing ImageEmbedder, which also imports Orange's Qt GUI stack.
@st.cache_resource
def load_embedder():
    return SqueezenetModel()


def extract_features(image: Image.Image, embedder: SqueezenetModel) -> np.ndarray:
    """Create the same 1,000 SqueezeNet features used by Orange's embedder."""
    image = image.convert("RGB")
    image = image.resize((227, 227), Image.Resampling.LANCZOS)

    # Use Orange's own SqueezeNet preprocessing and prediction implementation.
    preprocessed_image = embedder.preprocess(image)
    vectors = embedder.predict(preprocessed_image)

    features = np.asarray(vectors, dtype=float)

    if features.ndim == 1:
        features = features.reshape(1, -1)

    if features.ndim != 2 or features.shape[0] != 1:
        raise ValueError(
            f"Unexpected SqueezeNet output shape: {features.shape}. "
            "Expected one image represented by one feature row."
        )

    return features


# 4. WEBSITE SETTINGS
st.set_page_config(
    page_title="PLANTCARE",
    page_icon="🌿",
    layout="centered",
)

st.title("🌿 PLANTCARE")
st.subheader("Plant Disease Detection System")
st.write("Upload a leaf image to identify its predicted plant disease category.")


# 5. UPLOAD IMAGE
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"],
)


# 6. OPTIONAL MANUAL CROP
if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()

    try:
        original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as error:
        st.error(f"Could not open this image: {error}")
        st.stop()

    st.image(original_image, caption="Original uploaded image", width="stretch")

    st.write("### Choose how to prepare the image")
    image_choice = st.radio(
        "Image used for prediction",
        options=["Use original photo", "Crop leaf manually"],
        horizontal=True,
        help="Choose manual crop when the leaf is small or surrounded by distracting background.",
    )

    prediction_image = original_image

    if image_choice == "Crop leaf manually":
        st.info(
            "Adjust the crop box to include one whole leaf and as little extra background as practical. "
            "Do not crop only the diseased spot; include the leaf."
        )
        image_key = hashlib.sha256(image_bytes).hexdigest()[:12]
        cropped_image = st_cropper(
            original_image,
            realtime_update=True,
            box_color="#16A34A",
            aspect_ratio=None,
            return_type="image",
            key=f"plantcare_cropper_{image_key}",
        )

        if cropped_image is not None:
            prediction_image = cropped_image.convert("RGB")
            st.image(
                prediction_image,
                caption="Crop that will be used for prediction",
                width="stretch",
            )

    # 7. PREDICTION
    if st.button("Detect Disease", type="primary"):
        try:
            with st.spinner("Analysing leaf image..."):
                model = load_model()
                embedder = load_embedder()
                features = extract_features(prediction_image, embedder)

                # Use only the original feature attributes; do not add a target label.
                input_domain = Domain(model.original_domain.attributes)
                expected_features = len(input_domain.attributes)

                if features.shape[1] != expected_features:
                    raise ValueError(
                        f"Feature mismatch: the SVM expects {expected_features} "
                        f"features, but SqueezeNet produced {features.shape[1]}."
                    )

                # Create an Orange table and let the saved Orange SVM predict.
                orange_data = Table.from_numpy(input_domain, X=features)
                prediction = model(orange_data)

                class_var = model.domain.class_var
                if class_var is None:
                    raise ValueError("The saved model has no classification variable.")

                predicted_index = int(np.asarray(prediction).reshape(-1)[0])

                if not 0 <= predicted_index < len(class_var.values):
                    raise ValueError("The model returned an invalid predicted category.")

                predicted_label = class_var.values[predicted_index]

            st.success("Prediction completed!")
            st.subheader("Prediction Result")

            display_label = predicted_label.replace("___", " — ").replace("_", " ")
            st.markdown(f"### {display_label}")

            if image_choice == "Crop leaf manually":
                st.caption("Prediction used your manually cropped image.")
            else:
                st.caption("Prediction used the original uploaded image.")

        except Exception as error:
            st.error(f"Prediction failed: {error}")
