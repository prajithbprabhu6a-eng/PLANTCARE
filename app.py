
import streamlit as st
import pickle
import numpy as np
import tempfile

from pathlib import Path
from Orange.data import Domain, Table
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder


# 1. MODEL LOCATION

FOLDER = Path(__file__).resolve().parent
MODEL_PATH = FOLDER / "PlantCare_SVM.pkcls"


# 2. LOAD TRAINED SVM

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


# 3. LOAD SQUEEZENET

@st.cache_resource
def load_embedder():
    return ImageEmbedder(model="squeezenet")


# 4. WEBSITE SETTINGS

st.set_page_config(
    page_title="PLANTCARE",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 PLANTCARE")
st.subheader("Plant Disease Detection System")

st.write(
    "Upload a leaf image to identify its "
    "predicted plant disease category."
)


# 5. UPLOAD IMAGE

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)


# 6. PREDICTION

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    st.image(
        image_bytes,
        caption="Uploaded leaf image",
        width="stretch"
    )

    if st.button("Detect Disease", type="primary"):

        temp_path = None

        try:
            model = load_model()
            embedder = load_embedder()

            # Preserve original image
            suffix = (
                Path(uploaded_file.name).suffix.lower()
                or ".jpg"
            )

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False
            ) as temp:

                temp.write(image_bytes)
                temp_path = Path(temp.name)

            # Generate SqueezeNet features
            with st.spinner("Analysing leaf image..."):

                vectors = embedder([str(temp_path)])

                features = np.asarray(
                    vectors,
                    dtype=float
                )

                if features.ndim == 1:
                    features = features.reshape(1, -1)

                if features.ndim != 2 or features.shape[0] != 1:
                    raise ValueError(
                        "Unexpected embedding dimensions."
                    )

                # IMPORTANT:
                # Use only the original feature attributes.
                # Do not include the class variable here.

                input_domain = Domain(
                    model.original_domain.attributes
                )

                expected = len(input_domain.attributes)

                if features.shape[1] != expected:
                    raise ValueError(
                        f"Feature mismatch: expected {expected}, "
                        f"received {features.shape[1]}."
                    )

                # Create an Orange table without a target label.
                orange_data = Table.from_numpy(
                    input_domain,
                    X=features
                )

                # Let Orange transform and predict
                prediction = model(orange_data)

                class_var = model.domain.class_var

                if class_var is None:
                    raise ValueError(
                        "Model has no classification variable."
                    )

                predicted_index = int(
                    np.asarray(prediction).reshape(-1)[0]
                )

                if not (
                    0 <= predicted_index < len(class_var.values)
                ):
                    raise ValueError(
                        "Invalid predicted category."
                    )

                predicted_label = class_var.values[
                    predicted_index
                ]

            # DISPLAY RESULT

            st.success("Prediction completed!")

            st.subheader("Prediction Result")

            display_label = (
                predicted_label
                .replace("___", " — ")
                .replace("_", " ")
            )

            st.markdown(f"### {display_label}")

        except Exception as error:

            st.error(f"Prediction failed: {error}")

        finally:

            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
