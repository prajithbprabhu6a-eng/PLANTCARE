from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from Orange.data import Domain, Table
from Orange.base import Model
from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel

try:
    from streamlit_cropper import st_cropper
except ImportError:  # The app can still run without the optional cropper package.
    st_cropper = None


# -----------------------------------------------------------------------------
# Configuration and model loading
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "PlantCare_SVM.pkcls"
POTATO_MODEL_PATH = APP_DIR / "Potato_SVM.pkcls"
TOMATO_MODEL_PATH = APP_DIR / "Tomato_SVM.pkcls"
CORN_MODEL_PATH = APP_DIR / "Corn_SVM.pkcls"
BELL_PEPPER_MODEL_PATH = APP_DIR / "BellPepper_SVM.pkcls"
VALIDATOR_MODEL_PATH = APP_DIR / "PlantCare_Leaf_Validator.pkcls"
CROP_IDENTIFIER_MODEL_PATH = APP_DIR / "Crop_Identifier_SVM.pkcls"

CROP_OPTIONS = ["Select crop", "Corn", "Tomato", "Bell Pepper", "Potato"]

st.set_page_config(
    page_title="PLANTCARE | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} was not found. Place the Orange-trained model "
            "in the same folder as app.py."
        )
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_potato_model():
    """Load the experimental Potato-only SVM saved from Orange."""
    if not POTATO_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{POTATO_MODEL_PATH.name} was not found. Place the saved Potato-specific "
            "Orange model in the same folder as app.py."
        )
    with POTATO_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_tomato_model():
    """Load the Tomato-only SVM saved from the Orange experiment."""
    if not TOMATO_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{TOMATO_MODEL_PATH.name} was not found. Place the saved Tomato-specific "
            "Orange model in the same folder as app.py."
        )
    with TOMATO_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_corn_model():
    """Load the Corn-specific SVM saved from Orange."""
    if not CORN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{CORN_MODEL_PATH.name} was not found. Place the Corn-specific "
            "Orange model in the same folder as app.py."
        )
    with CORN_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_bell_pepper_model():
    """Load the Bell Pepper-specific SVM saved from Orange."""
    if not BELL_PEPPER_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{BELL_PEPPER_MODEL_PATH.name} was not found. Place the Bell Pepper-specific "
            "Orange model in the same folder as app.py."
        )
    with BELL_PEPPER_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_disease_model(selected_crop: str):
    """Choose the saved crop-specific SVM for the selected crop."""
    if selected_crop == "Potato":
        return load_potato_model()
    if selected_crop == "Tomato":
        return load_tomato_model()
    if selected_crop == "Corn":
        return load_corn_model()
    if selected_crop == "Bell Pepper":
        return load_bell_pepper_model()
    raise ValueError(f"Unsupported crop selection: {selected_crop}")


@st.cache_resource(show_spinner=False)
def load_crop_identifier_model():
    """Load the dedicated four-crop identifier trained in Orange."""
    if not CROP_IDENTIFIER_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{CROP_IDENTIFIER_MODEL_PATH.name} was not found. Save the four-crop "
            "identifier from Orange and place it beside app.py."
        )
    with CROP_IDENTIFIER_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_validator():
    if not VALIDATOR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{VALIDATOR_MODEL_PATH.name} was not found. Place the Orange-trained "
            "leaf validator model in the same folder as app.py."
        )
    with VALIDATOR_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource(show_spinner=False)
def load_embedder() -> SqueezenetModel:
    # Keep Orange's own SqueezeNet implementation to match both trained models.
    return SqueezenetModel()


def clear_uploaded_image() -> None:
    """Clear the uploader through its session-state key."""
    st.session_state["plantcare_upload"] = None


def crop_from_label(label: str) -> Optional[str]:
    """Infer the crop family from the Orange class label."""
    text = str(label).lower().replace("_", " ").replace("-", " ")

    if "tomato" in text:
        return "Tomato"
    if "potato" in text:
        return "Potato"
    if "corn" in text or "maize" in text:
        return "Corn"
    if "capsicum" in text or "bell pepper" in text or "pepper bell" in text:
        return "Bell Pepper"
    return None


def pretty_label(label: str) -> str:
    return str(label).replace("___", " · ").replace("_", " ").strip()


def open_uploaded_image(image_bytes: bytes) -> Image.Image:
    """Open the upload and respect EXIF orientation before processing."""
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def image_quality_notes(image: Image.Image) -> list[str]:
    """Simple capture checks; these are guidance, not disease detection."""
    notes: list[str] = []
    width, height = image.size

    if min(width, height) < 160:
        notes.append(
            "This image is quite small. A closer, higher-resolution photograph may help."
        )

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mean_brightness = float(gray.mean())
    if mean_brightness < 45:
        notes.append("The image looks quite dark. Try taking it in brighter, even light.")
    elif mean_brightness > 235:
        notes.append("The image looks very bright. Avoid strong glare or direct flash.")

    return notes


def extract_features(image: Image.Image, embedder: SqueezenetModel) -> np.ndarray:
    """Extract the same 1,000 SqueezeNet features used by Orange Image Embedding."""
    rgb_image = image.convert("RGB")
    resized = rgb_image.resize((227, 227), Image.Resampling.LANCZOS)
    preprocessed = embedder.preprocess(resized)
    vectors = embedder.predict(preprocessed)

    features = np.asarray(vectors, dtype=float)
    if features.ndim == 1:
        features = features.reshape(1, -1)

    if features.ndim != 2 or features.shape[0] != 1:
        raise ValueError(
            f"Unexpected SqueezeNet output shape {features.shape}; "
            "expected one feature row for the uploaded image."
        )
    return features


def predict_class_label(image: Image.Image, model, embedder: SqueezenetModel) -> str:
    """Run an Orange classifier on one image using the saved feature domain."""
    features = extract_features(image, embedder)

    if not hasattr(model, "original_domain"):
        raise ValueError("The saved Orange model does not contain its original feature domain.")

    input_domain = Domain(model.original_domain.attributes)
    expected_features = len(input_domain.attributes)
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch: the model expects {expected_features} features, "
            f"but SqueezeNet produced {features.shape[1]}."
        )

    orange_data = Table.from_numpy(input_domain, X=features)
    prediction = model(orange_data)

    class_var = model.domain.class_var
    if class_var is None:
        raise ValueError("The saved model has no classification variable.")

    predicted_index = int(np.asarray(prediction).reshape(-1)[0])
    if not 0 <= predicted_index < len(class_var.values):
        raise ValueError("The model returned an invalid class index.")

    return str(class_var.values[predicted_index])


def model_probabilities(image, model, embedder):
    """Return model-provided probabilities when available, otherwise None."""
    try:
        features = extract_features(image, embedder)
        domain = Domain(model.original_domain.attributes)
        data = Table.from_numpy(domain, X=features)
        probs = np.asarray(model(data, Model.Probs), dtype=float).reshape(-1)
        labels = list(model.domain.class_var.values)
        if len(probs) != len(labels) or not np.all(np.isfinite(probs)):
            return None
        if np.any(probs < 0) or np.any(probs > 1) or not np.isclose(probs.sum(), 1, atol=0.02):
            return None
        return {str(label): float(prob) for label, prob in zip(labels, probs)}
    except Exception:
        return None


def crop_identifier_summary(image: Image.Image, embedder: SqueezenetModel):
    """Identify the crop with the dedicated four-class crop SVM."""
    crop_model = load_crop_identifier_model()
    predicted_label = predict_class_label(image, crop_model, embedder)
    predicted_crop = crop_from_label(predicted_label)
    if predicted_crop is None:
        return None

    probabilities = model_probabilities(image, crop_model, embedder)
    confidence = probabilities.get(predicted_label) if probabilities else None
    margin = None
    if probabilities:
        ranked = sorted(probabilities.values(), reverse=True)
        if len(ranked) >= 2:
            margin = float(ranked[0] - ranked[1])

    return {
        "crop": predicted_crop,
        "label": predicted_label,
        "probability": confidence,
        "margin": margin,
    }


def disease_report(label):
    """General observation and next steps, not a confirmed diagnosis."""
    name = label.lower().replace("_", " ")
    if "healthy" in name:
        return ("The model selected the healthy category.",
                "Continue monitoring the plant. Check other leaves if symptoms appear.")
    if "rust" in name:
        return ("Rust diseases can cause coloured pustules or spots on leaves.",
                "Inspect nearby leaves and seek local agricultural advice if symptoms spread.")
    if "blight" in name:
        return ("Blight categories are associated with areas of leaf tissue damage.",
                "Inspect the plant and nearby plants. Consult a local agricultural expert to confirm the cause.")
    if "spot" in name:
        return ("Leaf spot categories are associated with discoloured patches on leaves.",
                "Monitor affected leaves and seek confirmation before applying treatment.")
    return ("The model selected a disease category.",
            "Compare symptoms across the plant and consult a local agricultural expert for confirmation.")


def predict_label(image: Image.Image, model, embedder: SqueezenetModel) -> tuple[str, Optional[str]]:
    """Run the disease classifier and infer the crop family from its class label."""
    label = predict_class_label(image, model, embedder)
    return label, crop_from_label(label)


def predict_supported_leaf(image: Image.Image, validator, embedder: SqueezenetModel) -> tuple[bool, str]:
    """Return whether the binary Orange validator accepts this supported leaf image."""
    label = predict_class_label(image, validator, embedder)
    normalized = "_".join(label.lower().replace("-", " ").split())

    # Orange normally uses the directory names as class labels. Accept the
    # common spaced variants too, but fail closed for unexpected labels.
    if normalized in {"supported_leaf", "supported"}:
        return True, label
    if normalized in {"not_supported", "not_supported_leaf", "unsupported", "unsupported_leaf"}:
        return False, label

    raise ValueError(
        "The leaf validator returned an unexpected class label: "
        f"{label!r}. Expected 'Supported_Leaf' or 'Not_Supported'."
    )


# -----------------------------------------------------------------------------
# Visual design
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --forest:#183f32; --leaf:#2f7655; --mint:#e7f2e9; --ink:#20332b; --muted:#687a70; }
      html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
      [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 8% 0%, #edf6ed 0%, #f7f8f4 38%, #f3f6f1 100%);
        color:var(--ink) !important;
      }
      /* Explicit dark text is needed when Streamlit is using a dark theme
         underneath our custom pale backgrounds. */
      [data-testid="stAppViewContainer"] .stMarkdown,
      [data-testid="stAppViewContainer"] .stMarkdown p,
      [data-testid="stAppViewContainer"] .stMarkdown li,
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
      [data-testid="stSidebar"],
      [data-testid="stSidebar"] .stMarkdown,
      [data-testid="stSidebar"] .stMarkdown p,
      [data-testid="stSidebar"] .stMarkdown li,
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color:#20332b !important;
      }
      [data-testid="stSidebar"] {
        background:#eef4ed !important;
        border-right:1px solid #dce8dc;
      }
      [data-testid="stAppViewContainer"] label,
      [data-testid="stSidebar"] label,
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color:#385545 !important;
      }
      [data-testid="stAppViewContainer"] input,
      [data-testid="stAppViewContainer"] textarea,
      [data-testid="stAppViewContainer"] [data-baseweb="select"] *,
      [data-testid="stSidebar"] input,
      [data-testid="stSidebar"] [data-baseweb="select"] * {
        color:#20332b !important;
      }
      [data-testid="stFileUploader"] section,
      [data-testid="stFileUploader"] small,
      [data-testid="stFileUploader"] button {
        color:#385545 !important;
      }
      /* Hide Streamlit's native Share/star/edit/three-dot toolbar. */
      header[data-testid="stHeader"] { display:none !important; height:0 !important; }
      div[data-testid="stToolbar"] { display:none !important; height:0 !important; }
      #MainMenu { visibility:hidden !important; }
      footer { visibility:hidden !important; }
      [data-testid="stSidebar"] { background:#eef4ed; border-right:1px solid #dce8dc; }
      .block-container { max-width:1240px; padding-top:2rem; padding-bottom:3.5rem; }
      h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--forest); letter-spacing:-.035em; }
      .brand-row { display:flex; align-items:center; gap:12px; margin-bottom:1.1rem; }
      .brand-mark { display:flex; align-items:center; justify-content:center; width:46px; height:46px; border-radius:15px; background:#1e513d; color:white; font-size:24px; box-shadow:0 8px 22px rgba(24,63,50,.18); }
      .brand-name { font-family:'Manrope',sans-serif; color:#183f32; font-weight:800; font-size:1.13rem; letter-spacing:.13em; }
      .brand-sub { color:#728277; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin-top:1px; }
      .hero { background:linear-gradient(120deg,#173f31 0%,#245c43 62%,#347652 100%); color:#fff; border-radius:26px; padding:2rem 2.1rem; box-shadow:0 18px 45px rgba(28,75,53,.17); position:relative; overflow:hidden; margin:.5rem 0 1.5rem 0; }
      .hero:after { content:'✦'; position:absolute; right:7%; top:-34px; font-size:190px; color:rgba(255,255,255,.055); transform:rotate(12deg); }
      .hero-kicker { color:#b9dbc4; font-size:.75rem; font-weight:700; letter-spacing:.19em; text-transform:uppercase; margin-bottom:.65rem; }
      .hero-title { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(2rem,4vw,3.2rem); font-weight:800; line-height:1.05; letter-spacing:-.055em; max-width:650px; }
      .hero-copy { color:#e0eee4; font-size:1rem; line-height:1.65; max-width:660px; margin-top:.85rem; }
      .hero-tags { display:flex; gap:8px; flex-wrap:wrap; margin-top:1.25rem; }
      .hero-tag { border:1px solid rgba(226,245,231,.24); background:rgba(255,255,255,.09); padding:6px 11px; border-radius:999px; color:#f0f8f1; font-size:.76rem; }
      .section-eyebrow { color:#62816d; font-size:.73rem; font-weight:700; text-transform:uppercase; letter-spacing:.16em; margin-bottom:.3rem; }
      .section-title { font-family:'Manrope',sans-serif; color:#183f32; font-size:1.55rem; font-weight:800; letter-spacing:-.04em; margin-bottom:.3rem; }
      .section-copy { color:#718077; font-size:.91rem; margin-bottom:1.05rem; }
      .soft-card { background:rgba(255,255,255,.87); border:1px solid #e1eae0; border-radius:21px; padding:1.15rem 1.25rem; box-shadow:0 7px 22px rgba(28,61,43,.045); }
      .mini-label { color:#718077; text-transform:uppercase; font-size:.69rem; font-weight:700; letter-spacing:.13em; }
      .mini-value { color:#183f32; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.2rem; margin-top:3px; }
      .result-card { background:linear-gradient(145deg,#ffffff,#f0f7ef); border:1px solid #d9e8d8; border-radius:22px; padding:1.35rem 1.45rem; box-shadow:0 10px 28px rgba(30,75,49,.07); }
      .result-label { color:#65816b; text-transform:uppercase; letter-spacing:.15em; font-size:.69rem; font-weight:800; }
      .result-value { color:#194a35; font-family:'Manrope',sans-serif; font-size:clamp(1.45rem,3vw,2.1rem); font-weight:800; line-height:1.2; margin:.45rem 0; }
      .notice { color:#53675b; background:#f0f5ed; border-left:4px solid #76a982; padding:.8rem 1rem; border-radius:9px; font-size:.86rem; line-height:1.55; }
      /* App-owned navigation and About page components. */
      .nav-kicker { color:#718077; font-size:.68rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin:0 0 .25rem .15rem; }
      div[data-testid="stRadio"] > label { display:none; }
      div[data-testid="stRadio"] div[role="radiogroup"] { gap:.55rem; }
      div[data-testid="stRadio"] div[role="radiogroup"] label { background:rgba(255,255,255,.78); border:1px solid #dce8dc; border-radius:999px; padding:.42rem 1rem; color:#385545 !important; }
      div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background:#1e513d; border-color:#1e513d; color:#fff !important; box-shadow:0 5px 14px rgba(24,63,50,.14); }
      div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color:#fff !important; }
      .about-panel { height:100%; background:rgba(255,255,255,.9); border:1px solid #e1eae0; border-radius:20px; padding:1.2rem 1.3rem; box-shadow:0 7px 22px rgba(28,61,43,.045); }
      .about-panel h3 { margin:.2rem 0 .55rem 0; font-size:1.06rem; }
      .about-panel p { color:#65766b; line-height:1.65; margin-bottom:0; font-size:.9rem; }
      .about-icon { width:40px; height:40px; display:flex; align-items:center; justify-content:center; border-radius:13px; background:#e8f2e8; font-size:1.25rem; margin-bottom:.8rem; }
      .team-card { min-height:116px; background:rgba(255,255,255,.92); border:1px solid #e0e9df; border-radius:17px; padding:1rem 1.05rem; margin-bottom:.75rem; box-shadow:0 6px 18px rgba(28,61,43,.04); }
      .team-name { color:#183f32; font-family:'Manrope',sans-serif; font-size:.98rem; font-weight:800; line-height:1.35; }
      .team-role { color:#718077; font-size:.79rem; margin-top:.42rem; }
      .about-step { background:#f2f7f0; border:1px solid #e1eadf; border-radius:14px; padding:.85rem .9rem; min-height:95px; }
      .about-step strong { color:#245b40; display:block; font-size:.88rem; margin-bottom:.3rem; }
      .about-step span { color:#718077; font-size:.79rem; line-height:1.5; }
      .about-note { background:#f0f5ed; border-left:4px solid #76a982; padding:.85rem 1rem; border-radius:10px; color:#53675b; font-size:.84rem; line-height:1.6; }
      .footer { color:#7c8b80; font-size:.78rem; text-align:center; padding:1.5rem 0 .3rem; }
      div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#245e43,#347a52); border:0; border-radius:13px; padding:.72rem 1.15rem; font-weight:700; box-shadow:0 7px 18px rgba(37,97,66,.18); }
      div.stButton > button[kind="primary"]:hover { background:linear-gradient(90deg,#1d5039,#2d6e49); border:0; }
      div[data-testid="stFileUploader"] { background:#fbfdf9; border:1px dashed #a9c5ad; border-radius:16px; padding:.55rem; }
      div[data-testid="stSelectbox"] label, div[data-testid="stRadio"] label { color:#385545; font-weight:600; }
      [data-testid="stMetric"] { background:#fff; border:1px solid #e2ebe0; padding:13px 15px; border-radius:15px; }
      hr { border-color:#e0e9df; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Primary navigation and About page
# -----------------------------------------------------------------------------
st.markdown('<div class="nav-kicker">PLANTCARE workspace</div>', unsafe_allow_html=True)
current_page = st.radio(
    "Navigate PLANTCARE",
    ["Disease Detection", "About PlantCare"],
    horizontal=True,
    label_visibility="collapsed",
    key="plantcare_page_navigation",
)

if current_page == "About PlantCare":
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">🌿</div>
          <div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Plant health assistant</div></div>
        </div>
        <div class="hero">
          <div class="hero-kicker">About the project</div>
          <div class="hero-title">Helping make plant<br>health screening clearer.</div>
          <div class="hero-copy">PLANTCARE is an image-based plant disease classification prototype. It analyses an uploaded leaf photograph and provides a model-generated category for supported crops.</div>
          <div class="hero-tags"><span class="hero-tag">4 supported crops</span><span class="hero-tag">Image validation</span><span class="hero-tag">Orange · SqueezeNet + SVM</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-eyebrow">The project</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">What is PLANTCARE?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">A school AI project exploring how image classification can support an initial look at plant leaf health.</div>',
        unsafe_allow_html=True,
    )
    info_left, info_right = st.columns(2, gap="large")
    with info_left:
        st.markdown(
            """
            <div class="about-panel">
              <div class="about-icon">🌱</div>
              <h3>Our purpose</h3>
              <p>To build a simple tool that accepts leaf photographs and classifies them into disease or healthy categories learned by the selected crop model. The prototype is intended for educational demonstration and preliminary screening.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info_right:
        st.markdown(
            """
            <div class="about-panel">
              <div class="about-icon">🧠</div>
              <h3>How it works</h3>
              <p>The application checks whether the image appears to show a supported leaf, identifies the crop, then runs the corresponding crop-specific classifier. It displays the predicted category and model probability when available.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-eyebrow">Supported crops</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Four crop categories</div>', unsafe_allow_html=True)
    crop_cols = st.columns(4, gap="medium")
    crop_cards = [("🌽", "Corn"), ("🍅", "Tomato"), ("🫑", "Bell Pepper"), ("🥔", "Potato")]
    for col, (emoji, crop_name) in zip(crop_cols, crop_cards):
        with col:
            st.markdown(
                f'<div class="about-step"><strong>{emoji} {crop_name}</strong><span>Supported by a crop-specific disease classifier.</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-eyebrow">The workflow</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">From photo to result</div>', unsafe_allow_html=True)
    step_cols = st.columns(4, gap="medium")
    steps = [
        ("01 · Upload", "Choose a crop and add a clear leaf photograph."),
        ("02 · Validate", "The image validator checks whether the upload is a supported leaf."),
        ("03 · Classify", "The crop identifier and matching disease model analyse the image."),
        ("04 · Review", "Read the predicted category and any available model probability."),
    ]
    for col, (heading, detail) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="about-step"><strong>{heading}</strong><span>{detail}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-eyebrow">The people behind the project</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Meet the team</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">The team members and their project responsibilities.</div>',
        unsafe_allow_html=True,
    )
    team_members = [
        ("Prajith B Prabhu", "Project Leader"),
        ("Abhinav Jayakumar", "Data Curator and Preprocessor"),
        ("Akhil Sreeraj", "Model Developer"),
        ("Harsh Chandra Nair", "Tester"),
        ("Sreehari A.", "Video Editor"),
    ]
    team_cols = st.columns(3, gap="medium")
    for index, (member_name, member_role) in enumerate(team_members):
        with team_cols[index % 3]:
            st.markdown(
                f'<div class="team-card"><div class="team-name">{member_name}</div><div class="team-role">{member_role}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="about-note">PLANTCARE is an AI-based screening prototype, not a confirmed agricultural diagnosis. Predictions can be incorrect, especially when photographs differ from the images used to train the models. Verify symptoms and seek qualified agricultural advice before making treatment decisions.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer">PLANTCARE · A student project on image-based plant disease classification</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">🌿</div>
          <div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Plant health assistant</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### How to use")
    st.markdown(
        "1. Choose the crop.\n"
        "2. Upload a clear leaf photograph.\n"
        "3. Crop around one whole leaf (recommended).\n"
        "4. Select **Detect disease**."
    )
    st.divider()
    st.markdown("### Supported crops")
    st.markdown("🌽 Corn  ·  🍅 Tomato  ·  🫑 Bell pepper  ·  🥔 Potato")
    st.divider()
    st.caption("Model pipeline: leaf-image validation, then the crop-specific SqueezeNet + SVM classifier selected by the user.")


# -----------------------------------------------------------------------------
# Top-right PLANTCARE dashboard menu
# -----------------------------------------------------------------------------
# This is an app-owned three-dot menu. It does not alter Streamlit's native
# toolbar/menu. The popover opens on demand and stays out of the main workspace.
_menu_spacer, _menu_col = st.columns([0.91, 0.09], vertical_alignment="center")
with _menu_col:
    with st.popover("⋮", help="Open the PLANTCARE dashboard", use_container_width=True):
        st.markdown("### PLANTCARE dashboard")
        st.caption("Project overview and model availability")
        _model_rows = [
            ("Four-crop identifier", CROP_IDENTIFIER_MODEL_PATH),
            ("Leaf validator", VALIDATOR_MODEL_PATH),
            ("Tomato specialist", TOMATO_MODEL_PATH),
            ("Potato specialist", POTATO_MODEL_PATH),
            ("Corn specialist", CORN_MODEL_PATH),
            ("Bell Pepper specialist", BELL_PEPPER_MODEL_PATH),
            ("Legacy all-crop model (reference only)", MODEL_PATH),
        ]
        _available_models = sum(path.exists() for _, path in _model_rows)
        _m1, _m2 = st.columns(2)
        _m1.metric("Supported crops", "4")
        _m2.metric("Model files", f"{_available_models}/{len(_model_rows)}")
        st.markdown("**Model status**")
        for _model_name, _model_path in _model_rows:
            if _model_path.exists():
                st.markdown(f"✅ {_model_name}")
            else:
                st.markdown(f"⚠️ {_model_name} — file not found")
        st.divider()
        st.markdown("**Analysis workflow**")
        st.markdown("1. Upload and frame one whole leaf.\n2. Validate the leaf image.\n3. Identify the crop with the four-crop model.\n4. Run the matching disease specialist and review the report.")
        st.caption("Model probabilities, when available, are not the same as measured accuracy.")


# -----------------------------------------------------------------------------
# Header and introduction
# -----------------------------------------------------------------------------
st.markdown("<div style='height:1px;background:#e0e9df;margin:.25rem 0 1.1rem 0;'></div>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">🌱</div>
      <div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Smart crop disease classification</div></div>
    </div>
    <div class="hero">
      <div class="hero-kicker">Plant health · Image-based screening</div>
      <div class="hero-title">A clearer view of<br>your plant's health.</div>
      <div class="hero-copy">Upload a leaf image to receive a model-generated disease category for corn, tomato, bell pepper or potato.</div>
      <div class="hero-tags"><span class="hero-tag">4 crop types</span><span class="hero-tag">Leaf image check</span><span class="hero-tag">Orange · SqueezeNet + SVM</span><span class="hero-tag">Optional manual crop</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Upload and preparation workspace
# -----------------------------------------------------------------------------
st.markdown('<div class="section-eyebrow">01 · Image analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Start with a leaf photograph</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-copy">Choose the plant first, then upload a clear image. Cropping is optional.</div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    selected_crop = st.selectbox(
        "Which crop is in the photograph?",
        CROP_OPTIONS,
        index=0,
        help="Choose the crop shown in the photograph. PLANTCARE will use that crop’s specialist model.",
    )
    uploaded_file = st.file_uploader(
        "Upload leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG.",
        key="plantcare_upload",
    )
    use_crop = st.checkbox(
        "Crop around one whole leaf before prediction (recommended)",
        value=True,
        help="Recommended for outdoor photographs: keep one complete leaf inside the crop and exclude most surrounding soil and foliage.",
    )


prediction_image: Optional[Image.Image] = None
original_image: Optional[Image.Image] = None
quality_notes: list[str] = []

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    try:
        original_image = open_uploaded_image(image_bytes)
    except Exception as exc:
        st.error(f"This image could not be opened: {exc}")
        st.stop()

    quality_notes = image_quality_notes(original_image)

    st.markdown("#### Image preview")
    preview_col, crop_col = st.columns(2, gap="large")
    with preview_col:
        st.image(original_image, caption="Original photograph", width="stretch")
        st.caption(f"Image size: {original_image.width} × {original_image.height} pixels")
    prediction_image = original_image

    if use_crop:
        if st_cropper is None:
            st.warning(
                "The cropper package is not installed. Add `streamlit-cropper` "
                "to requirements.txt and redeploy, or uncheck manual cropping."
            )
        else:
            with crop_col:
                st.markdown("**Adjust the crop around one whole leaf**")
                digest = hashlib.sha256(image_bytes).hexdigest()[:12]
                try:
                    cropped = st_cropper(
                        original_image,
                        realtime_update=True,
                        box_color="#2f7655",
                        aspect_ratio=None,
                        return_type="image",
                        key=f"plantcare_crop_{digest}",
                    )
                    if cropped is not None:
                        prediction_image = cropped.convert("RGB")
                        st.image(
                            prediction_image,
                            caption="Selected crop used for prediction",
                            width="stretch",
                        )
                except Exception as exc:
                    st.warning(f"The cropper could not be displayed ({exc}). The original image will be used.")
                    prediction_image = original_image

    with st.expander("Zoom preview — inspect leaf details", expanded=False):
        st.caption("Visual inspection only. Zoom does not change the image used for prediction.")
        zoom = st.slider("Zoom level", 1.0, 4.0, 2.0, 0.25)
        x = st.slider("Horizontal position", 0, 100, 50)
        y = st.slider("Vertical position", 0, 100, 50)
        w, h = prediction_image.size
        zw, zh = max(1, int(w / zoom)), max(1, int(h / zoom))
        left, top = int((w - zw) * x / 100), int((h - zh) * y / 100)
        detail = prediction_image.crop((left, top, left + zw, top + zh))
        st.image(detail, caption="Magnified preview (not used for prediction)", width="stretch")

    for note in quality_notes:
        st.warning(note)

    if selected_crop == "Select crop":
        st.info("Choose the crop type above before running detection.")

    detect_col, clear_col = st.columns([1, 0.32])
    with detect_col:
        detect_clicked = st.button(
            "🌿  Detect disease",
            type="primary",
            use_container_width=True,
            disabled=(selected_crop == "Select crop"),
        )
    with clear_col:
        st.button("Clear", use_container_width=True, on_click=clear_uploaded_image)

    if detect_clicked:
        try:
            with st.spinner("Checking the image and preparing the PLANTCARE prediction..."):
                embedder = load_embedder()
                validator = load_validator()
                is_supported_leaf, validator_label = predict_supported_leaf(
                    prediction_image, validator, embedder
                )

            st.markdown("---")
            st.markdown('<div class="section-eyebrow">02 · Image validation</div>', unsafe_allow_html=True)

            if not is_supported_leaf:
                st.error("Image not accepted — please upload a supported crop leaf")
                st.markdown(
                    "The image validator classified this upload as **Not Supported**. "
                    "PLANTCARE has not run disease detection on it."
                )
                st.info(
                    "Upload a clear photograph of a corn, tomato, bell pepper or potato leaf. "
                    "The validator can make mistakes, so try a clearer image if you believe this is a supported leaf."
                )
            else:
                st.success("Image passed the supported-leaf check.")

                # Use the dedicated four-crop identifier before selecting a disease model.
                # Automatic correction is only applied when the crop probability is
                # high and clearly separated from the runner-up. Otherwise, retain
                # the user's selection and display an advisory warning.
                crop_check = crop_identifier_summary(prediction_image, embedder)
                effective_crop = selected_crop
                if crop_check is None:
                    st.warning(
                        "The crop identifier could not map this image to a supported crop. "
                        "PLANTCARE will use your selected crop; please verify it."
                    )
                else:
                    suggested_crop = crop_check["crop"]
                    crop_confidence = crop_check["probability"]
                    crop_margin = crop_check["margin"]
                    confident_crop_mismatch = (
                        suggested_crop != selected_crop
                        and crop_confidence is not None
                        and crop_confidence >= 0.80
                        and crop_margin is not None
                        and crop_margin >= 0.25
                    )
                    if confident_crop_mismatch:
                        effective_crop = suggested_crop
                        st.warning(
                            f"Crop selection corrected: you selected **{selected_crop}**, "
                            f"but the dedicated crop identifier predicts **{suggested_crop}** "
                            f"({crop_confidence:.1%} model probability). PLANTCARE will use the "
                            f"{suggested_crop} disease model for this image."
                        )
                    elif suggested_crop != selected_crop:
                        probability_text = (
                            f" ({crop_confidence:.1%} model probability)"
                            if crop_confidence is not None else ""
                        )
                        st.warning(
                            f"The crop identifier suggests **{suggested_crop}**{probability_text}, "
                            f"while you selected **{selected_crop}**. The disagreement is not "
                            "strong enough to change models automatically; double-check your selection."
                        )
                    elif crop_confidence is not None:
                        st.success(
                            f"Crop check agrees: **{selected_crop}** "
                            f"({crop_confidence:.1%} model probability)."
                        )
                    else:
                        st.info(f"Crop identifier predicts **{suggested_crop}**; probability output is unavailable.")

                st.info(f"Using the **{effective_crop}** specialist disease model.")

                with st.spinner("Running disease classification..."):
                    model = load_disease_model(effective_crop)
                    predicted_label, predicted_crop = predict_label(
                        prediction_image, model, embedder
                    )

                st.markdown('<div class="section-eyebrow">03 · Model result</div>', unsafe_allow_html=True)
                if predicted_crop is not None and predicted_crop != effective_crop:
                    st.warning(
                        "The specialist model's label contains a different crop name than the crop identifier selected. "
                        "Please verify the model file and class labels before relying on this result."
                    )
                is_healthy = "healthy" in predicted_label.lower()
                status_text = "Healthy category predicted" if is_healthy else "Disease category predicted"
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="result-label">{status_text}</div>
                      <div class="result-value">{pretty_label(predicted_label)}</div>
                      <div style="color:#6b7e71;font-size:.88rem;">Crop used: {effective_crop} (user selected: {selected_crop})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                probabilities = model_probabilities(prediction_image, model, embedder)
                if probabilities is not None and predicted_label in probabilities:
                    confidence = probabilities[predicted_label]
                    st.metric("Model probability for predicted class", f"{confidence:.1%}")
                    st.progress(confidence)
                    st.caption("Model probability is not measured accuracy or a guarantee of correctness.")
                    if confidence < 0.7:
                        st.warning("Low model confidence. Try a clearer photo and verify the result.")
                else:
                    st.caption("Confidence unavailable: this model did not return usable probabilities.")
                description, next_step = disease_report(predicted_label)
                with st.expander("Disease report", expanded=True):
                    st.markdown(f"**Predicted category:** {pretty_label(predicted_label)}")
                    st.markdown(f"**Crop used:** {effective_crop}")
                    st.write(description)
                    st.markdown("**Suggested next step**")
                    st.write(next_step)
                    st.caption("Screening only. Confirm symptoms before making treatment decisions.")

                report_lines = [
                    "PLANTCARE — Plant Health Screening Report",
                    "===========================================",
                    "",
                    f"User-selected crop: {selected_crop}",
                    f"Crop identifier result: {crop_check['crop'] if crop_check else 'Unavailable'}",
                    f"Crop used for disease model: {effective_crop}",
                    f"Predicted category: {pretty_label(predicted_label)}",
                    f"Model probability: {probabilities[predicted_label]:.1%}" if probabilities is not None and predicted_label in probabilities else "Model probability: unavailable",
                    "",
                    f"Observation: {description}",
                    f"Suggested next step: {next_step}",
                    "",
                    "AI-generated screening suggestion only; not a confirmed diagnosis. Verify crop and symptoms before treatment.",
                ]
                st.download_button(
                    "Download prediction report",
                    data="\n".join(report_lines),
                    file_name=f"PLANTCARE_{effective_crop.replace(' ', '_')}_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
                st.success("Prediction completed.")


                st.caption(
                    "This is an AI-generated classification suggestion, not a confirmed plant diagnosis. "
                    "Both image validation and disease classification can make mistakes, especially on field photographs "
                    "that differ from the training images."
                )
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption(
                "Check that both saved Orange models are in the same folder as app.py, "
                "and that the installed package versions match the models."
            )
else:
    st.markdown(
        "<div class='soft-card'><div class='mini-label'>Ready when you are</div><div class='mini-value'>Upload a leaf image to begin</div><p style='color:#718077;margin-bottom:0;font-size:.88rem;'>Choose one of the four supported crops and add a JPG or PNG photograph.</p></div>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Supported classes and footer
# -----------------------------------------------------------------------------
with st.expander("Model files and supported disease categories"):
    if VALIDATOR_MODEL_PATH.exists():
        st.success("Leaf validator model file found.")
    else:
        st.warning(f"Missing {VALIDATOR_MODEL_PATH.name}. Disease detection will not run until the validator model is added beside app.py.")
    if POTATO_MODEL_PATH.exists():
        st.success("Potato-specific disease model file found.")
    else:
        st.warning(f"Missing {POTATO_MODEL_PATH.name}. Potato predictions cannot run until this model is added beside app.py.")
    if TOMATO_MODEL_PATH.exists():
        st.success("Tomato-specific disease model file found.")
    else:
        st.warning(f"Missing {TOMATO_MODEL_PATH.name}. Tomato predictions cannot run until this model is added beside app.py.")
    if CROP_IDENTIFIER_MODEL_PATH.exists():
        st.success("Four-crop identifier model file found.")
    else:
        st.warning(f"Missing {CROP_IDENTIFIER_MODEL_PATH.name}. Crop verification will not run until this model is added beside app.py.")
    for crop, path in [("Corn", CORN_MODEL_PATH), ("Bell Pepper", BELL_PEPPER_MODEL_PATH)]:
        if path.exists():
            st.success(f"{crop} model file found.")
        else:
            st.warning(f"Missing {path.name}.")

st.markdown(
    "<div class='footer'>PLANTCARE · Orange Image Embedding with SqueezeNet and an SVM classifier<br>Uploaded images are processed for prediction by this app code and are not saved to local files.</div>",
    unsafe_allow_html=True,
)
