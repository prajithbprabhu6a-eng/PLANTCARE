from __future__ import annotations

import csv
import hashlib
import io
import json
import pickle
from datetime import datetime
from html import escape as html_escape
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

AUTO_CROP_OPTION = "I don't know — identify automatically"
CROP_OPTIONS = [AUTO_CROP_OPTION, "Corn", "Tomato", "Bell Pepper", "Potato"]

st.set_page_config(
    page_title="PLANTCARE | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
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
    """Clear the uploader and any result associated with the previous image."""
    st.session_state["plantcare_upload"] = None
    st.session_state.pop("plantcare_last_result", None)
    st.session_state.pop("plantcare_last_error", None)


def route_to_detection_with_crop(crop_name: str) -> None:
    """Route to the detector and preselect the chosen crop."""
    st.session_state["plantcare_selected_crop"] = crop_name
    st.session_state["plantcare_nav_group"] = "Detect"
    st.session_state["plantcare_nav_page"] = "Disease Detection"


def navigate_to_page(page_name: str) -> None:
    """Set the grouped navigation state for a destination page."""
    st.session_state["plantcare_nav_page"] = page_name
    st.session_state["plantcare_nav_group"] = PAGE_TO_GROUP[page_name]


def sync_nav_page_to_group() -> None:
    """When a top-level group changes, select its first page if needed."""
    selected_group = st.session_state.get("plantcare_nav_group", "Detect")
    allowed_pages = NAV_GROUPS.get(selected_group, NAV_GROUPS["Detect"])
    if st.session_state.get("plantcare_nav_page") not in allowed_pages:
        st.session_state["plantcare_nav_page"] = allowed_pages[0]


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


def image_quality_assessment(image: Image.Image) -> dict[str, object]:
    """Return rough photo-capture hints; these are not disease or leaf validation."""
    width, height = image.size
    gray_image = image.convert("L")
    mean_brightness = float(np.asarray(gray_image, dtype=np.float32).mean())

    # A small Laplacian-variance heuristic can flag very soft images. It is only
    # a hint: leaf texture, background and camera conditions affect this value.
    sample = gray_image.copy()
    sample.thumbnail((320, 320), Image.Resampling.LANCZOS)
    gray = np.asarray(sample, dtype=np.float32)
    if min(gray.shape) >= 3:
        laplacian = (
            gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
            + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
        )
        edge_detail = float(np.var(laplacian))
    else:
        edge_detail = 0.0

    if mean_brightness < 45:
        lighting = "Too dark"
    elif mean_brightness > 235:
        lighting = "Very bright"
    else:
        lighting = "Looks balanced"

    if edge_detail < 35:
        focus_hint = "May be soft"
    else:
        focus_hint = "No obvious softness flag"

    return {
        "width": width,
        "height": height,
        "lighting": lighting,
        "focus_hint": focus_hint,
        "edge_detail": edge_detail,
    }


def image_quality_notes(image: Image.Image) -> list[str]:
    """Simple capture checks; they are guidance, not disease detection."""
    quality = image_quality_assessment(image)
    notes: list[str] = []

    if min(int(quality["width"]), int(quality["height"])) < 160:
        notes.append("This image is quite small. A closer, higher-resolution photograph may help.")
    if quality["lighting"] == "Too dark":
        notes.append("The image looks quite dark. Try taking it in brighter, even light.")
    elif quality["lighting"] == "Very bright":
        notes.append("The image looks very bright. Avoid strong glare or direct flash.")
    if quality["focus_hint"] == "May be soft":
        notes.append("The photo may be slightly out of focus. This is only a rough image-quality hint; try a steadier, sharper photograph if possible.")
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


def disease_information(label: str) -> dict[str, object]:
    """Return cautious, general educational information for a model class label."""
    name = str(label).lower().replace("_", " ").replace("___", " ")

    if "healthy" in name:
        return {
            "heading": "Healthy category",
            "overview": (
                "The classifier selected the healthy category from the classes it was trained to recognise. "
                "This is not a guarantee that the entire plant is free from every possible problem."
            ),
            "signs": "The model did not select one of its trained disease categories for this image.",
            "next_step": (
                "Continue normal observation. Check several leaves and the whole plant over time, "
                "especially if new marks, yellowing or wilting appear."
            ),
        }

    if "common rust" in name or "rust" in name:
        return {
            "heading": "About rust diseases",
            "overview": (
                "Rust diseases are fungal plant diseases. On leaves they commonly appear as small "
                "rust-coloured, orange-brown or reddish-brown raised spots or pustules. The exact "
                "appearance depends on the crop and the rust species."
            ),
            "signs": (
                "Look for scattered orange, brown or reddish pustules; check whether similar marks "
                "are present on other leaves. Do not identify a rust species from colour alone."
            ),
            "next_step": (
                "Inspect nearby leaves and monitor whether the marks are spreading. Avoid handling "
                "wet foliage where practical, and ask a local agricultural extension worker to "
                "confirm the disease before choosing any treatment."
            ),
        }

    if "gray leaf spot" in name or "grey leaf spot" in name:
        return {
            "heading": "About gray leaf spot",
            "overview": (
                "Gray leaf spot is a fungal leaf disease category most commonly associated with corn. "
                "It can produce elongated, gray-to-tan lesions that follow the direction of the leaf veins."
            ),
            "signs": (
                "Compare the image for long, narrow, rectangular-looking gray or tan patches, often "
                "running parallel with the veins. Similar-looking leaf damage can have other causes."
            ),
            "next_step": (
                "Check several leaves on the same plant and look for a repeated pattern. Record how "
                "the symptoms change and seek local agricultural confirmation before taking treatment action."
            ),
        }

    if "early blight" in name:
        return {
            "heading": "About early blight",
            "overview": (
                "Early blight is a plant disease category that commonly affects tomato and potato. "
                "It is often associated with brown leaf lesions that may develop darker concentric rings."
            ),
            "signs": (
                "Look for brown spots that may have a ring-like or target pattern, often first noticed "
                "on older leaves. The pattern is a clue, not proof of the disease."
            ),
            "next_step": (
                "Inspect other leaves and note whether affected areas are increasing. Keep observations "
                "of the crop and consult a local agricultural expert to distinguish early blight from "
                "other leaf-spot problems."
            ),
        }

    if "late blight" in name:
        return {
            "heading": "About late blight",
            "overview": (
                "Late blight is a serious disease category affecting crops such as potato and tomato. "
                "It can cause irregular, water-soaked-looking areas that darken as leaf tissue is damaged."
            ),
            "signs": (
                "Look for irregular pale, water-soaked-looking or darkening patches, and check whether "
                "symptoms are appearing on more than one leaf. Visual inspection alone cannot confirm it."
            ),
            "next_step": (
                "Treat a possible late-blight result as a reason to seek prompt local agricultural advice. "
                "Do not apply a chemical based only on this automated prediction."
            ),
        }

    if "bacterial" in name:
        return {
            "heading": "About bacterial leaf diseases",
            "overview": (
                "Bacterial leaf diseases can produce dark or water-soaked-looking lesions, sometimes "
                "with yellowing around affected areas. Their appearance overlaps with fungal diseases "
                "and environmental damage."
            ),
            "signs": (
                "Compare the shape and edges of the spots, any surrounding yellowing, and whether "
                "similar symptoms occur on nearby leaves. These signs are not specific enough to "
                "confirm a bacterial cause by themselves."
            ),
            "next_step": (
                "Avoid working among wet plants where practical, monitor spread, and obtain a local "
                "agricultural diagnosis before deciding on control measures."
            ),
        }

    if "leaf mold" in name or "mould" in name or "mold" in name or "mildew" in name:
        return {
            "heading": "About mold or mildew categories",
            "overview": (
                "Mold and mildew labels refer to diseases that may produce visible fungal growth or "
                "patches on plant surfaces. The exact symptoms and organism depend on the crop and class."
            ),
            "signs": (
                "Look for unusual surface growth or discoloured patches, and inspect both sides of "
                "the leaf in good light. Dust, spray residue and other diseases can look similar."
            ),
            "next_step": (
                "Monitor affected leaves and compare symptoms across the plant. Seek agricultural "
                "confirmation before selecting a treatment."
            ),
        }

    if "virus" in name or "mosaic" in name or "yellow leaf curl" in name:
        return {
            "heading": "About viral disease categories",
            "overview": (
                "Plant-virus categories can be associated with uneven leaf colouring, mottling, curling "
                "or changes in plant growth. These symptoms can also result from insects, nutrient issues "
                "or environmental stress."
            ),
            "signs": (
                "Look for repeated mottled colour patterns, curling or unusual new growth across more "
                "than one leaf. A photograph cannot confirm the presence of a virus."
            ),
            "next_step": (
                "Check the plant and nearby plants for similar symptoms and seek local agricultural "
                "advice. Do not assume a viral infection or remove plants solely because of this prediction."
            ),
        }

    if "spot" in name:
        return {
            "heading": "About leaf-spot diseases",
            "overview": (
                "Leaf-spot labels cover several possible diseases. They often appear as separate "
                "discoloured patches or lesions, but fungi, bacteria and non-infectious stress can "
                "produce similar patterns."
            ),
            "signs": (
                "Compare the size, shape, colour and edges of the spots, and check whether they have "
                "yellowing around them or are appearing on multiple leaves."
            ),
            "next_step": (
                "Monitor the affected leaves and take clear photographs over time. Get the cause "
                "confirmed before applying any treatment."
            ),
        }

    if "blight" in name:
        return {
            "heading": "About blight categories",
            "overview": (
                "Blight is a broad name used for plant diseases that damage leaf tissue and may cause "
                "brown, dry or expanding areas. Different crops and blight types have different causes."
            ),
            "signs": (
                "Look for damaged or drying leaf areas and note their shape, location and rate of change. "
                "A model category does not identify the exact pathogen."
            ),
            "next_step": (
                "Inspect the rest of the plant and nearby plants. Seek local agricultural confirmation "
                "before deciding on disease control."
            ),
        }

    return {
        "heading": "About this predicted category",
        "overview": (
            "The model selected this category from the labels available in its training data. "
            "The label is an image-classification result, not a laboratory-confirmed diagnosis."
        ),
        "signs": (
            "Compare the leaf with reliable crop-specific references and examine more than one leaf. "
            "Similar symptoms can have different causes."
        ),
        "next_step": (
            "Take clear photographs, monitor the plant and consult a local agricultural expert "
            "before making treatment decisions."
        ),
    }


def create_pdf_report(report_data: dict) -> bytes:
    """Build a formatted PDF report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage,
        KeepTogether,
    )

    buffer = io.BytesIO()
    page_width, _ = A4
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="PLANTCARE Plant Health Screening Report",
        author="PLANTCARE",
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="PlantTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=26, textColor=colors.HexColor("#183f32"),
        alignment=TA_LEFT, spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="PlantSubtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9, leading=13, textColor=colors.HexColor("#62766a"), spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="PlantSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12, leading=15, textColor=colors.HexColor("#245b40"),
        spaceBefore=12, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="PlantBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=9.2, leading=14, textColor=colors.HexColor("#293b32"), spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="PlantSmall", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=7.8, leading=11, textColor=colors.HexColor("#65766b"),
    ))
    styles.add(ParagraphStyle(
        name="PlantCell", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.7, leading=12, textColor=colors.HexColor("#293b32"),
    ))

    def para(value: object, style: str = "PlantBody") -> Paragraph:
        return Paragraph(html_escape(str(value)), styles[style])

    story = [
        Paragraph("PLANTCARE", styles["PlantTitle"]),
        Paragraph("Plant Health Screening Report", styles["PlantSubtitle"]),
    ]

    thumb_bytes = report_data.get("image_bytes")
    if thumb_bytes:
        try:
            from reportlab.lib.utils import ImageReader
            image_stream = io.BytesIO(thumb_bytes)
            image_reader = ImageReader(image_stream)
            image_width, image_height = image_reader.getSize()
            scale = min((58 * mm) / image_width, (42 * mm) / image_height)
            image_stream.seek(0)
            photo = PDFImage(
                image_stream,
                width=image_width * scale,
                height=image_height * scale,
            )
            photo.hAlign = "LEFT"
            story.extend([photo, Spacer(1, 5 * mm)])
        except Exception:
            pass

    model_probability = report_data.get("probability")
    probability_text = f"{model_probability:.1%}" if isinstance(model_probability, (int, float)) else "Not available"
    summary_rows = [
        [para("Crop used", "PlantSmall"), para(report_data["effective_crop"], "PlantCell")],
        [para("Selected crop", "PlantSmall"), para(report_data["selected_crop"], "PlantCell")],
        [para("Crop identifier", "PlantSmall"), para(report_data.get("crop_identifier", "Unavailable"), "PlantCell")],
        [para("Predicted category", "PlantSmall"), para(report_data["pretty_label"], "PlantCell")],
        [para("Model probability", "PlantSmall"), para(probability_text, "PlantCell")],
        [para("Image file", "PlantSmall"), para(report_data.get("filename", "Uploaded image"), "PlantCell")],
        [para("Generated", "PlantSmall"), para(report_data["generated_at"], "PlantCell")],
    ]
    summary_table = Table(summary_rows, colWidths=[42 * mm, page_width - 36 * mm - 42 * mm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f7f1")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f1e7")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d7e4d6")),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#dce7db")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([Paragraph("Prediction summary", styles["PlantSection"]), summary_table])

    info = report_data["disease_info"]
    story.extend([
        Paragraph("Disease information", styles["PlantSection"]),
        para(info["overview"]),
        Paragraph("Signs to compare", styles["PlantSection"]),
        para(info["signs"]),
        Paragraph("Suggested next step", styles["PlantSection"]),
        para(info["next_step"]),
        Spacer(1, 5 * mm),
        para(
            "Important: PLANTCARE provides an AI-generated screening suggestion, not a confirmed "
            "plant diagnosis. Model probability is not measured accuracy and is not a guarantee "
            "that the prediction is correct. Symptoms can overlap between diseases and can also "
            "be caused by non-disease factors. Confirm the crop and symptoms with a qualified "
            "local agricultural professional before making treatment decisions.",
            "PlantSmall",
        ),
    ])

    def add_footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dce7db"))
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 14 * mm, page_width - 18 * mm, 14 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#718077"))
        canvas.drawString(18 * mm, 9 * mm, "PLANTCARE | Educational plant-health screening")
        canvas.drawRightString(page_width - 18 * mm, 9 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    return buffer.getvalue()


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


# Grouped site navigation keeps the header compact while preserving every page.
NAV_GROUPS = {
    "Detect": ["Disease Detection", "Scan History"],
    "Explore": ["Crop Explorer", "Compare Photos", "Disease Library"],
    "Learn": ["Photo Guide", "How It Works", "Model Insights", "FAQs"],
    "About": ["About PlantCare"],
}
PAGE_TO_GROUP = {page: group for group, pages in NAV_GROUPS.items() for page in pages}

# Shared catalogue used by the library, crop explorer and comparison tools.
DISEASE_CATALOG = {
    "Corn": [
        ("Common Rust", "Corn_(maize)___Common_rust_"),
        ("Gray Leaf Spot", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"),
        ("Northern Leaf Blight", "Corn_(maize)___Northern_Leaf_Blight"),
        ("Healthy", "Corn_(maize)___healthy"),
    ],
    "Tomato": [
        ("Bacterial Spot", "Tomato___Bacterial_spot"),
        ("Early Blight", "Tomato___Early_blight"),
        ("Late Blight", "Tomato___Late_blight"),
        ("Healthy", "Tomato___healthy"),
    ],
    "Potato": [
        ("Early Blight", "Potato___Early_blight"),
        ("Late Blight", "Potato___Late_blight"),
        ("Healthy", "Potato___healthy"),
    ],
    "Bell Pepper": [
        ("Bacterial Spot", "Pepper,_bell___Bacterial_spot"),
        ("Healthy", "Pepper,_bell___healthy"),
    ],
}

CROP_PRESENTATION = {
    "Corn": ("🌽", "Maize", "Four supported categories covering common corn leaf conditions."),
    "Tomato": ("🍅", "Tomato", "Four supported categories for common tomato leaf conditions."),
    "Potato": ("🥔", "Potato", "Three supported categories, including early blight, late blight and healthy."),
    "Bell Pepper": ("🫑", "Bell pepper", "Two supported categories: bacterial spot and healthy."),
}

# -----------------------------------------------------------------------------
# Visual design
# -----------------------------------------------------------------------------
st.session_state.setdefault("plantcare_appearance", "Light")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --forest:#183f32; --leaf:#2f7655; --mint:#e7f2e9; --ink:#20332b; --muted:#687a70; }
      /* Remove the unwanted rectangular frame around the Streamlit page canvas.
         Keep borders on actual cards, inputs, navigation pills and buttons. */
      html, body, #root, #root > div, [data-testid="stApp"],
      [data-testid="stAppViewContainer"], [data-testid="stMain"],
      [data-testid="stMainBlockContainer"], section.main {
        outline: 0 !important;
        border: 0 !important;
        box-shadow: none !important;
      }
      [data-testid="stAppViewContainer"]::before,
      [data-testid="stAppViewContainer"]::after,
      [data-testid="stMain"]::before,
      [data-testid="stMain"]::after {
        outline: 0 !important;
        border: 0 !important;
        box-shadow: none !important;
      }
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
      /* Responsive app navigation and the additional learning pages. */
      div[data-testid="stRadio"] div[role="radiogroup"] { flex-wrap:wrap; }
      .page-hero { background:linear-gradient(120deg,#173f31 0%,#245c43 68%,#3b805b 100%); color:#fff; border-radius:24px; padding:1.55rem 1.8rem; margin:.45rem 0 1.35rem; box-shadow:0 14px 35px rgba(28,75,53,.13); }
      .page-hero .eyebrow { color:#c4e0ca; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.45rem; }
      .page-hero .heading { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(1.65rem,3vw,2.35rem); font-weight:800; letter-spacing:-.045em; line-height:1.12; }
      .page-hero .copy { color:#e5f0e7; font-size:.94rem; line-height:1.6; max-width:800px; margin-top:.55rem; }
      .learn-card { background:rgba(255,255,255,.9); border:1px solid #e0e9df; border-radius:18px; padding:1.05rem 1.1rem; min-height:132px; box-shadow:0 6px 18px rgba(28,61,43,.035); }
      .learn-card .card-icon { font-size:1.3rem; margin-bottom:.4rem; }
      .learn-card .card-title { color:#204a36; font-family:'Manrope',sans-serif; font-weight:800; font-size:.99rem; margin-bottom:.3rem; }
      .learn-card .card-copy { color:#687a70; font-size:.85rem; line-height:1.55; }
      .tip-good { border-left:4px solid #54936b; background:#edf5ed; color:#385545; padding:.85rem 1rem; border-radius:10px; line-height:1.55; }
      .tip-caution { border-left:4px solid #c49b4c; background:#fbf6e9; color:#66552f; padding:.85rem 1rem; border-radius:10px; line-height:1.55; }
      .page-section { color:#183f32; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.15rem; margin:.8rem 0 .55rem; }
      div[data-testid="stSelectbox"] label, div[data-testid="stRadio"] label { color:#385545; font-weight:600; }
      [data-testid="stMetric"] { background:#fff; border:1px solid #e2ebe0; padding:13px 15px; border-radius:15px; }
      hr { border-color:#e0e9df; }
      /* Permanent navigation and compact project dashboard in the sidebar. */
      [data-testid="stSidebar"] { background:linear-gradient(180deg,#eef5ed 0%,#f5f8f2 100%) !important; }
      [data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
      .sidebar-brand { margin-bottom:1.25rem; }
      .sidebar-kicker { color:#789080; font-size:.66rem; font-weight:800; letter-spacing:.16em; margin:.15rem 0 .55rem .2rem; }
      .sidebar-nav-hint { color:#738477; font-size:.76rem; line-height:1.45; padding:.1rem .2rem .3rem; }
      .main-nav-heading { color:#718077; font-size:.68rem; font-weight:800; letter-spacing:.16em; margin:.15rem 0 .4rem .15rem; }
      [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] {
        display:flex; flex-direction:row; flex-wrap:wrap; align-items:center; gap:.45rem;
        background:rgba(255,255,255,.72); border:1px solid #e0e9df;
        border-radius:16px; padding:.55rem .65rem;
      }
      [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] label {
        margin:0; border-radius:999px; padding:.48rem .82rem;
      }
      .sidebar-subkicker { margin-top:1rem; }
      .sidebar-divider { height:1px; background:#dce7dc; margin:.7rem 0 1rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
      [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { display:flex; flex-direction:column; align-items:stretch; gap:.35rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label { width:100%; box-sizing:border-box; border-radius:11px; padding:.52rem .72rem; background:rgba(255,255,255,.58); border:1px solid transparent; color:#395646 !important; font-size:.88rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background:#1e513d; border-color:#1e513d; color:#fff !important; box-shadow:0 5px 14px rgba(24,63,50,.12); }
      [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * { color:#fff !important; }
      .sidebar-dashboard-card { background:#fff; border:1px solid #dfe9dd; border-radius:17px; padding:.9rem .95rem .8rem; box-shadow:0 5px 15px rgba(28,61,43,.045); }
      .sidebar-card-top { display:flex; align-items:center; justify-content:space-between; gap:.4rem; }
      .sidebar-card-label { color:#7a8a7e; font-size:.63rem; font-weight:800; letter-spacing:.14em; }
      .sidebar-status-pill { border-radius:999px; padding:3px 8px; font-size:.61rem; font-weight:800; letter-spacing:.08em; }
      .sidebar-status-pill.ready { color:#286342; background:#e7f3e9; }
      .sidebar-status-pill.attention { color:#8b6525; background:#fbf1dc; }
      .sidebar-readiness-number { color:#1c5138; font-family:'Manrope',sans-serif; font-size:2rem; font-weight:800; line-height:1.2; margin-top:.55rem; }
      .sidebar-readiness-number span { color:#8a9b8e; font-size:1.03rem; font-weight:600; }
      .sidebar-readiness-copy { color:#6f8073; font-size:.75rem; margin-top:.05rem; }
      .sidebar-progress-track { height:6px; border-radius:99px; background:#eaf0e8; margin:.72rem 0 .45rem; overflow:hidden; }
      .sidebar-progress-fill { height:100%; background:linear-gradient(90deg,#4d9568,#86b88a); border-radius:99px; }
      .sidebar-readiness-foot { color:#738477; font-size:.69rem; }
      .sidebar-crop-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
      .sidebar-crop-grid span { background:rgba(255,255,255,.75); border:1px solid #e0e9df; border-radius:9px; padding:7px 8px; color:#3b5946; font-size:.73rem; }
      [data-testid="stSidebar"] [data-testid="stExpander"] { background:rgba(255,255,255,.65); border:1px solid #e1e9df; border-radius:12px; margin-top:.55rem; }
      [data-testid="stSidebar"] [data-testid="stExpander"] summary { color:#355342 !important; font-size:.82rem; font-weight:700; }
      .sidebar-model-row { display:flex; align-items:center; justify-content:space-between; gap:6px; padding:7px 0; border-bottom:1px solid #edf1eb; color:#496052; font-size:.74rem; }
      .sidebar-model-row:last-child { border-bottom:0; }
      .model-ok,.model-missing { font-size:.59rem; font-weight:800; letter-spacing:.05em; white-space:nowrap; }
      .model-ok { color:#38734d; }
      .model-missing { color:#986d29; }
      .sidebar-latest-card { background:rgba(255,255,255,.74); border:1px solid #e0e9df; border-radius:14px; padding:.8rem .9rem; margin-top:.75rem; }
      .sidebar-latest-crop { color:#1e513d; font-family:'Manrope',sans-serif; font-size:.95rem; font-weight:800; margin-top:.42rem; }
      .sidebar-latest-label { color:#617568; font-size:.74rem; line-height:1.4; margin-top:.12rem; }
      .sidebar-latest-label.muted { margin-top:.5rem; }
      .sidebar-footnote { color:#8a998d; font-size:.66rem; text-align:center; padding:1.2rem .2rem .25rem; }
      /* Website-style PlantCare masthead and grouped navigation. */
      section.main .brand-row { display:none !important; }
      .block-container { max-width:1280px; padding-top:1.15rem !important; padding-bottom:3.2rem; }
      .site-masthead { display:flex; align-items:center; gap:12px; min-height:56px; }
      .site-logo { width:43px; height:43px; display:flex; align-items:center; justify-content:center; border-radius:14px; background:linear-gradient(145deg,#1b6042,#2e8a5d); color:#fff; font-size:23px; box-shadow:0 7px 18px rgba(24,75,51,.16); }
      .site-wordmark { color:#173f30; font-family:'Manrope',sans-serif; font-size:1.08rem; font-weight:800; letter-spacing:.11em; line-height:1.15; }
      .site-tagline { color:#718276; text-transform:uppercase; font-size:.62rem; letter-spacing:.14em; margin-top:4px; }
      .header-action-note { color:#7a897e; font-size:.72rem; text-align:right; }
      .nav-subline { color:#718077; text-transform:uppercase; font-size:.64rem; letter-spacing:.16em; font-weight:800; margin:.3rem 0 .35rem .15rem; }
      [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] { gap:.38rem; padding:.42rem .5rem; border-radius:15px; }
      [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] label { padding:.43rem .72rem; font-size:.82rem; }
      .home-hero { display:grid; grid-template-columns:1.18fr .82fr; gap:1.4rem; align-items:center; background:linear-gradient(118deg,#153f31 0%,#205b40 58%,#347957 100%); border-radius:25px; padding:2rem 2.15rem; margin:.5rem 0 1.45rem; color:#fff; box-shadow:0 17px 38px rgba(28,75,53,.14); overflow:hidden; position:relative; }
      .home-hero:before { content:''; position:absolute; width:340px; height:340px; border-radius:50%; right:-95px; top:-170px; background:rgba(255,255,255,.055); }
      .home-hero-kicker { color:#c5e2cb; font-size:.7rem; font-weight:800; letter-spacing:.18em; text-transform:uppercase; margin-bottom:.7rem; }
      .home-hero-title { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(2rem,3.7vw,3.25rem); font-weight:800; line-height:1.04; letter-spacing:-.055em; max-width:660px; }
      .home-hero-title em { color:#c7e6cd; font-style:normal; }
      .home-hero-copy { color:#e0eee3; font-size:.96rem; line-height:1.7; margin-top:.85rem; max-width:650px; }
      .home-hero-tags { display:flex; flex-wrap:wrap; gap:7px; margin-top:1.15rem; }
      .home-hero-tag { color:#f1f8f2; background:rgba(255,255,255,.09); border:1px solid rgba(236,248,239,.22); border-radius:999px; padding:6px 10px; font-size:.7rem; }
      .home-hero-art { min-height:245px; position:relative; display:flex; justify-content:center; align-items:center; }
      .hero-art-disc { width:220px; height:220px; border-radius:50%; background:radial-gradient(circle at 35% 30%,rgba(196,232,196,.45),rgba(126,184,136,.12) 58%,rgba(255,255,255,.04) 70%); border:1px solid rgba(230,248,232,.15); display:flex; justify-content:center; align-items:center; box-shadow:inset 0 0 35px rgba(255,255,255,.06); }
      .hero-art-leaf { font-size:7.1rem; filter:drop-shadow(0 12px 15px rgba(0,0,0,.18)); transform:rotate(-9deg); }
      .hero-art-chip { position:absolute; background:rgba(250,255,249,.96); color:#214a35; border:1px solid rgba(220,239,222,.9); border-radius:13px; padding:9px 12px; box-shadow:0 10px 24px rgba(0,0,0,.14); min-width:130px; }
      .hero-art-chip strong { display:block; font-family:'Manrope',sans-serif; font-size:.78rem; }
      .hero-art-chip small { color:#718477; font-size:.65rem; }
      .hero-art-chip.top { top:18px; right:0; }
      .hero-art-chip.bottom { bottom:14px; left:0; }
      .quick-heading { color:#183f32; font-family:'Manrope',sans-serif; font-size:1.35rem; font-weight:800; letter-spacing:-.035em; margin:.35rem 0 .18rem; }
      .quick-copy { color:#77877b; font-size:.84rem; margin-bottom:.8rem; }
      .quick-card { min-height:126px; background:rgba(255,255,255,.92); border:1px solid #e0e9df; border-radius:17px; padding:1rem 1.05rem .85rem; box-shadow:0 5px 17px rgba(25,70,47,.035); transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease; }
      .quick-card-icon { font-size:1.3rem; margin-bottom:.42rem; }
      .quick-card-title { color:#204a36; font-family:'Manrope',sans-serif; font-size:.91rem; font-weight:800; margin-bottom:.23rem; }
      .quick-card-copy { color:#718176; font-size:.77rem; line-height:1.45; }
      .quick-action-row { margin-top:-.35rem; margin-bottom:.7rem; }
      .quick-action-row div.stButton > button { border-radius:10px; border:1px solid #dce8dc; background:#fff; color:#28563c; font-size:.78rem; padding:.42rem .7rem; box-shadow:none; }
      .quick-action-row div.stButton > button:hover { border-color:#8db99a; background:#f3f8f2; color:#194b32; }
      .section-divider { height:1px; background:#e1e9df; margin:1.35rem 0 1.2rem; }
      @media (max-width: 850px) {
        .home-hero { grid-template-columns:1fr; padding:1.6rem; }
        .home-hero-art { min-height:185px; }
        .hero-art-disc { width:165px; height:165px; }
        .hero-art-leaf { font-size:5.3rem; }
        .hero-art-chip.top { right:4%; top:2px; }
        .hero-art-chip.bottom { left:4%; bottom:0; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


if st.session_state.get("plantcare_appearance", "Light") == "Dark":
    st.markdown(
        """
        <style>
          [data-testid="stAppViewContainer"] { background:#111b16 !important; color:#e6eee8 !important; }
          [data-testid="stAppViewContainer"] .stMarkdown,
          [data-testid="stAppViewContainer"] .stMarkdown p,
          [data-testid="stAppViewContainer"] .stMarkdown li,
          [data-testid="stAppViewContainer"] label,
          [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
          [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p { color:#d5e2d8 !important; }
          [data-testid="stSidebar"] { background:#17251d !important; border-right:1px solid #2c4033 !important; }
          [data-testid="stSidebar"] .stMarkdown,
          [data-testid="stSidebar"] .stMarkdown p,
          [data-testid="stSidebar"] label,
          [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#d5e2d8 !important; }
          h1,h2,h3,.section-title,.page-section { color:#c5e2cc !important; }
          .brand-name,.mini-value,.team-name,.sidebar-readiness-number,.sidebar-latest-crop { color:#d7ecdc !important; }
          .brand-sub,.section-copy,.mini-label,.team-role,.card-copy,.about-panel p { color:#a2b5a8 !important; }
          .soft-card,.learn-card,.about-panel,.team-card,.sidebar-dashboard-card,.sidebar-latest-card,
          [data-testid="stAppViewContainer"] [data-testid="stMetric"] { background:#1b2a21 !important; border-color:#30483a !important; color:#e2ece5 !important; }
          .result-card { background:linear-gradient(145deg,#1d3025,#20392a) !important; border-color:#385b43 !important; }
          .result-value { color:#d8f0dc !important; }
          .sidebar-crop-grid span { background:#203126 !important; border-color:#344a39 !important; color:#d4e5d7 !important; }
          [data-testid="stSidebar"] [data-testid="stExpander"],
          [data-testid="stAppViewContainer"] [data-testid="stExpander"] { background:#1b2a21 !important; border-color:#344a39 !important; }
          [data-testid="stAppViewContainer"] input,
          [data-testid="stAppViewContainer"] textarea,
          [data-testid="stAppViewContainer"] [data-baseweb="select"] > div { background:#1a2a20 !important; color:#e4eee6 !important; border-color:#3b5544 !important; }
          [data-testid="stFileUploader"] section { background:#1b2a21 !important; border-color:#45634f !important; }
          [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] { background:#1a2a20 !important; border-color:#354b3b !important; }
          [data-testid="stAppViewContainer"] div[data-testid="stRadio"] div[role="radiogroup"] label { background:#24372a !important; border-color:#3c5543 !important; color:#dce9df !important; }
          .tip-good { background:#1d3425 !important; color:#cce4d2 !important; }
          .tip-caution { background:#3a3020 !important; color:#f0dfb9 !important; }
          .about-note,.notice { background:#203328 !important; color:#d2e4d6 !important; }
          .footer,.sidebar-footnote { color:#82988a !important; }
          hr { border-color:#304438 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Sidebar navigation and project dashboard
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-row sidebar-brand"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Plant health workspace</div></div></div><div class="sidebar-kicker">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-nav-hint">Use the top navigation groups to move between detection, exploration, learning and project information.</div>',
        unsafe_allow_html=True,
    )
    st.selectbox("Appearance", ["Light", "Dark"], key="plantcare_appearance", help="Switch the PlantCare workspace appearance.")

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-kicker">PROJECT OVERVIEW</div>', unsafe_allow_html=True)

    _core_model_rows = [
        ("Leaf validator", VALIDATOR_MODEL_PATH),
        ("Crop identifier", CROP_IDENTIFIER_MODEL_PATH),
        ("Tomato classifier", TOMATO_MODEL_PATH),
        ("Potato classifier", POTATO_MODEL_PATH),
        ("Corn classifier", CORN_MODEL_PATH),
        ("Bell Pepper classifier", BELL_PEPPER_MODEL_PATH),
    ]
    _ready_count = sum(path.exists() for _, path in _core_model_rows)
    _required_count = len(_core_model_rows)
    _readiness_label = "All core models found" if _ready_count == _required_count else f"{_required_count - _ready_count} model file(s) missing"
    _readiness_class = "ready" if _ready_count == _required_count else "attention"

    st.markdown(
        f'''<div class="sidebar-dashboard-card">
          <div class="sidebar-card-top"><span class="sidebar-card-label">SYSTEM STATUS</span><span class="sidebar-status-pill {_readiness_class}">{'READY' if _ready_count == _required_count else 'CHECK'}</span></div>
          <div class="sidebar-readiness-number">{_ready_count}<span> / {_required_count}</span></div>
          <div class="sidebar-readiness-copy">required model files available</div>
          <div class="sidebar-progress-track"><div class="sidebar-progress-fill" style="width:{(_ready_count / _required_count * 100) if _required_count else 0:.1f}%"></div></div>
          <div class="sidebar-readiness-foot">{html_escape(_readiness_label)}</div>
        </div>''',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-kicker sidebar-subkicker">SUPPORTED CROPS</div>', unsafe_allow_html=True)
    st.markdown(
        '''<div class="sidebar-crop-grid">
          <span>🌽 Corn</span><span>🍅 Tomato</span>
          <span>🥔 Potato</span><span>🫑 Bell Pepper</span>
        </div>''',
        unsafe_allow_html=True,
    )

    with st.expander("Model readiness details", expanded=False):
        for _model_name, _model_path in _core_model_rows:
            _exists = _model_path.exists()
            _status_class = "model-ok" if _exists else "model-missing"
            _status_text = "AVAILABLE" if _exists else "MISSING"
            st.markdown(
                f'<div class="sidebar-model-row"><span>{html_escape(_model_name)}</span><span class="{_status_class}">{_status_text}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption("The legacy all-crop model is not required by the current crop-specific prediction workflow.")

    with st.expander("How the analysis works", expanded=False):
        st.markdown(
            "1. The leaf validator checks the upload.\n"
            "2. The crop identifier checks the crop family.\n"
            "3. The matching crop-specific SVM predicts a category.\n"
            "4. The result can be saved as a PDF report."
        )
        st.caption("A model probability is not the same as measured test accuracy.")

    _latest_scan = st.session_state.get("plantcare_last_result")
    if _latest_scan:
        _latest_crop = html_escape(str(_latest_scan.get("effective_crop", "Unknown crop")))
        _latest_label = html_escape(pretty_label(str(_latest_scan.get("predicted_label", "Result available"))))
        st.markdown(
            f'<div class="sidebar-latest-card"><div class="sidebar-card-label">LATEST ANALYSIS</div><div class="sidebar-latest-crop">{_latest_crop}</div><div class="sidebar-latest-label">{_latest_label}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-latest-card"><div class="sidebar-card-label">LATEST ANALYSIS</div><div class="sidebar-latest-label muted">Your recent prediction will appear here.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-footnote">PLANTCARE · Educational screening prototype</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Primary page navigation and content
# A compact product-style masthead with four navigation groups and a short subnav.
_current_saved_page = st.session_state.get("plantcare_nav_page", "Disease Detection")
_default_group = PAGE_TO_GROUP.get(_current_saved_page, "Detect")
st.session_state.setdefault("plantcare_nav_group", _default_group)
st.session_state.setdefault("plantcare_nav_page", _current_saved_page)

_header_brand, _header_navigation, _header_action = st.columns([2.0, 5.4, 1.35], vertical_alignment="center")
with _header_brand:
    st.markdown(
        '<div class="site-masthead"><div class="site-logo">🌱</div><div><div class="site-wordmark">PLANTCARE</div><div class="site-tagline">Smart crop disease classification</div></div></div>',
        unsafe_allow_html=True,
    )
with _header_navigation:
    st.session_state.setdefault("plantcare_nav_group", _default_group)
    current_group = st.radio(
        "PlantCare navigation",
        list(NAV_GROUPS.keys()),
        horizontal=True,
        label_visibility="collapsed",
        key="plantcare_nav_group",
        on_change=sync_nav_page_to_group,
    )
with _header_action:
    if st.button("Start a scan", type="primary", use_container_width=True, key="plantcare_header_start_scan", on_click=navigate_to_page, args=("Disease Detection",)):
        pass

_page_options = NAV_GROUPS[current_group]
if len(_page_options) > 1:
    st.markdown('<div class="nav-subline">' + html_escape(current_group) + ' · choose a section</div>', unsafe_allow_html=True)
    current_page = st.radio(
        "Current PlantCare section",
        _page_options,
        horizontal=True,
        label_visibility="collapsed",
        key="plantcare_nav_page",
    )
else:
    current_page = _page_options[0]
    if st.session_state.get("plantcare_nav_page") != current_page:
        st.session_state["plantcare_nav_page"] = current_page
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

if current_page == "Scan History":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Your recent activity</div></div></div>
        <div class="page-hero"><div class="eyebrow">Your workspace</div><div class="heading">Recent scan history</div><div class="copy">Review recent predictions from this active app session, revisit their screening details and download individual PDF reports.</div></div>""",
        unsafe_allow_html=True,
    )
    history = st.session_state.get("plantcare_scan_history", [])
    if not history:
        st.markdown('<div class="soft-card"><div class="mini-label">No scans yet</div><div class="mini-value">Your history will appear here</div><p style="color:#718077;margin-bottom:0">Run a disease screening and this page will keep a temporary record for the current session.</p></div>', unsafe_allow_html=True)
    else:
        filter_options = ["All crops", "Corn", "Tomato", "Potato", "Bell Pepper"]
        filter_crop = st.selectbox("Filter history", filter_options, key="plantcare_history_filter")
        visible_history = [item for item in history if filter_crop == "All crops" or item.get("effective_crop") == filter_crop]
        h1, h2, h3 = st.columns(3)
        h1.metric("Saved scans", len(history))
        h2.metric("Crops represented", len({item.get("effective_crop") for item in history}))
        h3.metric("Visible results", len(visible_history))

        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Generated", "Crop", "Predicted category", "Model probability", "Image file"])
        for item in visible_history:
            probability_value = item.get("probability")
            writer.writerow([item.get("generated_at", ""), item.get("effective_crop", ""), pretty_label(item.get("predicted_label", "")), probability_value if probability_value is not None else "", item.get("filename", "")])
        st.download_button("Download history as CSV", csv_buffer.getvalue().encode("utf-8-sig"), file_name="PlantCare_scan_history.csv", mime="text/csv", key="plantcare_history_csv")

        for item in visible_history:
            with st.container(border=True):
                col_image, col_details, col_actions = st.columns([0.23, 0.52, 0.25], gap="medium")
                with col_image:
                    if item.get("image_bytes"):
                        st.image(item["image_bytes"], use_container_width=True)
                with col_details:
                    st.markdown(f"**{html_escape(item.get('effective_crop', 'Unknown crop'))}**")
                    st.markdown(f"{html_escape(pretty_label(item.get('predicted_label', 'Unknown category')))}")
                    st.caption(f"{html_escape(item.get('generated_at', 'Date unavailable'))} · {html_escape(item.get('filename', 'Uploaded image'))}")
                    if item.get("probability") is not None:
                        st.caption(f"Model probability: {item['probability']:.1%} (not measured accuracy)")
                with col_actions:
                    report_payload = {
                        "selected_crop": item.get("selected_crop", item.get("effective_crop", "Unknown")),
                        "effective_crop": item.get("effective_crop", "Unknown"),
                        "crop_identifier": (item.get("crop_check") or {}).get("crop", "Unavailable"),
                        "pretty_label": pretty_label(item.get("predicted_label", "Unknown")),
                        "probability": item.get("probability"),
                        "disease_info": item.get("disease_info", disease_information(item.get("predicted_label", ""))),
                        "image_bytes": item.get("image_bytes"),
                        "filename": item.get("filename", "Uploaded image"),
                        "generated_at": item.get("generated_at", "Not recorded"),
                    }
                    try:
                        report_bytes = create_pdf_report(report_payload)
                        st.download_button("Download PDF", report_bytes, file_name=f"PLANTCARE_history_{str(item.get('fingerprint', 'scan'))[:8]}.pdf", mime="application/pdf", key=f"history_pdf_{str(item.get('fingerprint', 'scan'))[:16]}", use_container_width=True)
                    except Exception as exc:
                        st.caption(f"PDF unavailable: {exc}")
        if st.button("Clear session history", key="plantcare_clear_history"):
            st.session_state["plantcare_scan_history"] = []
            st.rerun()
    st.markdown('<div class="tip-caution">History is held in Streamlit session memory. It is not a permanent account record and may disappear when the session ends or the app restarts.</div>', unsafe_allow_html=True)
    st.markdown('<div class="footer">PLANTCARE · Private session history</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "Crop Explorer":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Explore supported crops</div></div></div>
        <div class="page-hero"><div class="eyebrow">Crop knowledge</div><div class="heading">Explore the crops we support.</div><div class="copy">Choose a crop to see the categories its specialist classifier has been trained to recognise. The list describes model coverage, not every disease that can affect the crop.</div></div>""",
        unsafe_allow_html=True,
    )
    crop_cols = st.columns(4, gap="medium")
    for col, crop_name in zip(crop_cols, DISEASE_CATALOG.keys()):
        emoji, display_name, description = CROP_PRESENTATION[crop_name]
        with col:
            st.markdown(f'<div class="learn-card"><div class="card-icon">{emoji}</div><div class="card-title">{html_escape(display_name)}</div><div class="card-copy">{len(DISEASE_CATALOG[crop_name])} supported categories</div></div>', unsafe_allow_html=True)
            st.caption(description)
            if st.button(f"Explore {display_name}", key=f"explore_{crop_name}", use_container_width=True):
                st.session_state["plantcare_explorer_crop"] = crop_name
    selected_explorer_crop = st.selectbox("Choose a crop", list(DISEASE_CATALOG.keys()), key="plantcare_explorer_crop")
    st.markdown(f'<div class="page-section">{html_escape(selected_explorer_crop)} · supported categories</div>', unsafe_allow_html=True)
    entries = DISEASE_CATALOG[selected_explorer_crop]
    for start_index in range(0, len(entries), 2):
        row = st.columns(2, gap="medium")
        for col, (category_name, class_label) in zip(row, entries[start_index:start_index + 2]):
            info = disease_information(class_label)
            with col:
                with st.container(border=True):
                    st.markdown(f"**{'🌿' if category_name == 'Healthy' else '🔎'} {category_name}**")
                    st.write(info["overview"])
                    st.caption(info["signs"])
    st.button(
        "Use this crop in Disease Detection",
        type="primary",
        key="plantcare_explorer_use_crop",
        on_click=route_to_detection_with_crop,
        args=(selected_explorer_crop,),
    )
    st.markdown('<div class="tip-caution">PLANTCARE only predicts among the categories represented in the selected crop model. It is not a complete plant pathology reference.</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "Compare Photos":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Side-by-side photo review</div></div></div>
        <div class="page-hero"><div class="eyebrow">Visual comparison</div><div class="heading">Compare two leaf photographs.</div><div class="copy">Place two images side by side to inspect differences in leaf colour, markings and framing. This tool does not determine which image is healthy or diseased.</div></div>""",
        unsafe_allow_html=True,
    )
    compare_crop = st.selectbox("Crop being reviewed", list(DISEASE_CATALOG.keys()), key="plantcare_compare_crop")
    upload_a_col, upload_b_col = st.columns(2, gap="large")
    with upload_a_col:
        st.markdown("**Photograph A**")
        compare_a = st.file_uploader("Upload first leaf photo", type=["jpg", "jpeg", "png"], key="plantcare_compare_a")
    with upload_b_col:
        st.markdown("**Photograph B**")
        compare_b = st.file_uploader("Upload second leaf photo", type=["jpg", "jpeg", "png"], key="plantcare_compare_b")
    if compare_a is not None or compare_b is not None:
        display_a, display_b = st.columns(2, gap="large")
        for column, upload, title in [(display_a, compare_a, "Photograph A"), (display_b, compare_b, "Photograph B")]:
            with column:
                if upload is None:
                    st.info(f"{title}: no image uploaded yet.")
                else:
                    try:
                        photo = open_uploaded_image(upload.getvalue())
                        st.image(photo, caption=f"{title} · {upload.name}", use_container_width=True)
                        quality = image_quality_assessment(photo)
                        st.caption(f"{photo.width} × {photo.height} px · Lighting: {quality['lighting']} · Focus hint: {quality['focus_hint']}")
                    except Exception as exc:
                        st.error(f"Could not open {title}: {exc}")
    st.markdown('<div class="page-section">Reference symptoms for this crop</div>', unsafe_allow_html=True)
    chosen_category = st.selectbox("Choose a category to review", [name for name, _ in DISEASE_CATALOG[compare_crop]], key="plantcare_compare_category")
    selected_label = next(label for name, label in DISEASE_CATALOG[compare_crop] if name == chosen_category)
    selected_info = disease_information(selected_label)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**What this category means**")
        st.write(selected_info["overview"])
    with right:
        st.markdown("**Signs to compare**")
        st.write(selected_info["signs"])
    st.markdown('<div class="tip-caution">A side-by-side visual review is educational only. It does not run a disease classifier, establish a diagnosis or replace a qualified agricultural assessment.</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "Model Insights":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Model transparency</div></div></div>
        <div class="page-hero"><div class="eyebrow">Behind the models</div><div class="heading">Model insights and evaluation.</div><div class="copy">See which model files are present and optionally load measured evaluation metrics exported from your Orange experiments.</div></div>""",
        unsafe_allow_html=True,
    )
    model_rows = [
        ("Leaf validator", VALIDATOR_MODEL_PATH),
        ("Crop identifier", CROP_IDENTIFIER_MODEL_PATH),
        ("Corn classifier", CORN_MODEL_PATH),
        ("Tomato classifier", TOMATO_MODEL_PATH),
        ("Potato classifier", POTATO_MODEL_PATH),
        ("Bell Pepper classifier", BELL_PEPPER_MODEL_PATH),
    ]
    availability_cols = st.columns(3)
    ready = sum(path.exists() for _, path in model_rows)
    availability_cols[0].metric("Core model files", f"{ready}/{len(model_rows)}")
    availability_cols[1].metric("Crop specialists", "4")
    availability_cols[2].metric("Feature extractor", "SqueezeNet")
    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, (name, path) in zip(cols, model_rows[row_start:row_start + 3]):
            with col:
                status = "Available" if path.exists() else "Missing"
                st.markdown(f'<div class="learn-card"><div class="card-title">{html_escape(name)}</div><div class="card-copy">{html_escape(path.name)}<br><strong>{status}</strong></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-section">Load measured evaluation results</div>', unsafe_allow_html=True)
    st.write("Upload a `model_metrics.json` file exported or prepared from your Orange Test & Score results. Values must refer to the exact model version and evaluation split shown in the file.")
    metrics_file = st.file_uploader("Optional model_metrics.json", type=["json"], key="plantcare_metrics_json")
    metrics_data = None
    if metrics_file is not None:
        try:
            metrics_data = json.loads(metrics_file.getvalue().decode("utf-8"))
        except Exception as exc:
            st.error(f"Could not read the metrics JSON: {exc}")
    elif (APP_DIR / "model_metrics.json").exists():
        try:
            metrics_data = json.loads((APP_DIR / "model_metrics.json").read_text(encoding="utf-8"))
        except Exception as exc:
            st.error(f"The local model_metrics.json could not be read: {exc}")

    metrics_template = {
        "Corn": {"model_version": "Corn_SVM.pkcls version/date", "evaluated_on": "Untouched test split", "test_images": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None, "mcc": None},
        "Tomato": {"model_version": "Tomato_SVM.pkcls version/date", "evaluated_on": "Untouched test split", "test_images": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None, "mcc": None},
        "Potato": {"model_version": "Potato_SVM.pkcls version/date", "evaluated_on": "Untouched test split", "test_images": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None, "mcc": None},
        "Bell Pepper": {"model_version": "BellPepper_SVM.pkcls version/date", "evaluated_on": "Untouched test split", "test_images": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None, "mcc": None},
    }
    st.download_button("Download metrics JSON template", json.dumps(metrics_template, indent=2), file_name="model_metrics_template.json", mime="application/json", key="plantcare_metrics_template")
    if isinstance(metrics_data, dict) and metrics_data:
        shown = 0
        for crop_name, metrics in metrics_data.items():
            if not isinstance(metrics, dict):
                continue
            st.markdown(f"**{html_escape(str(crop_name))}** · {html_escape(str(metrics.get('model_version', 'Model version not specified')))}")
            st.caption(f"Evaluation split: {metrics.get('evaluated_on', 'Not specified')} · Test images: {metrics.get('test_images', 'Not specified')}")
            display_fields = []
            for metric_key, metric_label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("auc", "ROC-AUC"), ("mcc", "MCC")]:
                value = metrics.get(metric_key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if metric_key == "mcc":
                        display_value = f"{value:.3f}"
                    else:
                        display_value = f"{value * 100:.1f}%" if 0 <= value <= 1 else f"{value:.1f}%"
                    display_fields.append((metric_label, display_value))
            if display_fields:
                metric_cols = st.columns(min(3, len(display_fields)))
                for index, (metric_label, display_value) in enumerate(display_fields):
                    metric_cols[index % len(metric_cols)].metric(metric_label, display_value)
                shown += 1
        if shown == 0:
            st.info("The uploaded JSON contains no numeric evaluation metrics. Fill the template with actual Orange evaluation results.")
    else:
        st.info("No evaluation metrics are currently loaded. No accuracy or F1-score is invented or assumed. Add results from the exact model version you want to report.")
    st.markdown('<div class="tip-caution">Do not put per-image model probability in this report as accuracy. Use a held-out test split for final performance reporting, and label validation results separately.</div>', unsafe_allow_html=True)
    st.stop()

if current_page == "Disease Library":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Crop knowledge centre</div></div></div>
        <div class="page-hero"><div class="eyebrow">Reference centre</div><div class="heading">Disease library</div><div class="copy">Explore the categories supported by the current PLANTCARE classifiers. Use the symptom notes as educational references, not as proof of a disease.</div></div>""",
        unsafe_allow_html=True,
    )
    disease_catalog = DISEASE_CATALOG
    filter_col, search_col = st.columns([0.38, 0.62], gap="medium")
    with filter_col:
        library_crop = st.selectbox("Filter by crop", ["All crops", *disease_catalog.keys()], key="plantcare_library_crop")
    with search_col:
        library_search = st.text_input("Search categories", placeholder="Try ‘late blight’ or ‘rust’", key="plantcare_library_search").strip().lower()
    crops_to_show = disease_catalog if library_crop == "All crops" else {library_crop: disease_catalog[library_crop]}
    visible_entries = 0
    for crop_name, entries in crops_to_show.items():
        filtered_entries = [(category_name, class_label) for category_name, class_label in entries if not library_search or library_search in category_name.lower() or library_search in crop_name.lower()]
        if not filtered_entries:
            continue
        visible_entries += len(filtered_entries)
        st.markdown(f'<div class="page-section">{html_escape(crop_name)}</div>', unsafe_allow_html=True)
        cols = st.columns(2, gap="medium")
        for index, (category_name, class_label) in enumerate(filtered_entries):
            info = disease_information(class_label)
            with cols[index % 2]:
                with st.expander(f"{'🌿' if category_name == 'Healthy' else '🔎'}  {category_name}", expanded=False):
                    st.markdown(f"**{html_escape(info['heading'])}**")
                    st.write(info["overview"])
                    st.markdown("**Signs to compare**")
                    st.write(info["signs"])
                    st.markdown("**Suggested next step**")
                    st.write(info["next_step"])
    if visible_entries == 0:
        st.info("No categories match that search. Try another disease name or choose All crops.")
    st.markdown(
        '<div class="tip-caution"><strong>Important:</strong> A category appearing in this library means it is part of the model label set. It does not mean PLANTCARE can detect every disease affecting that crop. Similar symptoms can have different causes.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="footer">PLANTCARE · Educational crop reference</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "Photo Guide":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Image capture guide</div></div></div>
        <div class="page-hero"><div class="eyebrow">Before you upload</div><div class="heading">A better photo starts with a clear leaf.</div><div class="copy">The quality and framing of the photograph can affect an image classifier. These simple checks help provide a more useful image for screening.</div></div>""",
        unsafe_allow_html=True,
    )
    guide_cols = st.columns(2, gap="medium")
    guide_cards = [
        ("☀️", "Use even light", "Photograph in bright, indirect daylight. Avoid deep shadows, strong glare and flash reflections."),
        ("🍃", "Show one clear leaf", "Keep one whole leaf or one clearly affected section visible. Make sure the leaf is in focus."),
        ("📷", "Keep the camera steady", "Avoid motion blur. Tap to focus on the leaf and use a high-resolution original photo."),
        ("🧹", "Reduce distractions", "Keep fingers, labels and unrelated objects out of the frame. A simple background can make the leaf easier to inspect."),
    ]
    for i, (icon, title, detail) in enumerate(guide_cards):
        with guide_cols[i % 2]:
            st.markdown(f'<div class="learn-card"><div class="card-icon">{icon}</div><div class="card-title">{title}</div><div class="card-copy">{detail}</div></div>', unsafe_allow_html=True)
            st.write("")
    st.markdown('<div class="page-section">Before pressing Detect disease</div>', unsafe_allow_html=True)
    st.markdown(
        """<div class="tip-good">✓ Confirm that the selected crop matches the leaf in the photograph.<br>✓ Check that disease symptoms are visible and the image is not blurry.<br>✓ Use the crop tool to focus on the leaf when the background is distracting.</div>""",
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.markdown(
        """<div class="tip-caution">Avoid heavily edited, filtered or compressed images. If the plant has several different symptoms, take separate photographs and assess them individually. A photo alone may not be enough to identify the cause.</div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="footer">PLANTCARE · Photo guidance for image-based screening</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "How It Works":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Behind the prediction</div></div></div>
        <div class="page-hero"><div class="eyebrow">The workflow</div><div class="heading">From leaf photograph to screening result.</div><div class="copy">PLANTCARE combines image validation, crop identification and crop-specific disease classification in one Streamlit application.</div></div>""",
        unsafe_allow_html=True,
    )
    workflow = [
        ("01", "Upload", "Choose a supported crop and upload a JPG, JPEG or PNG leaf photograph. Manual cropping is available."),
        ("02", "Validate", "A leaf validator checks whether the image resembles a supported leaf image. Unsupported uploads are stopped."),
        ("03", "Identify crop", "A four-crop identifier provides an additional crop check. A strong mismatch can change which specialist is used."),
        ("04", "Classify", "Orange SqueezeNet image features are passed to the selected crop-specific Support Vector Machine (SVM)."),
        ("05", "Review", "The app displays the predicted class, model probability when available, educational notes and a PDF report."),
    ]
    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, (number, heading, detail) in zip(cols, workflow[row_start:row_start + 3]):
            with col:
                st.markdown(f'<div class="learn-card"><div class="mini-label">STEP {number}</div><div class="card-title" style="margin-top:.45rem">{heading}</div><div class="card-copy">{detail}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-section">Technology used</div>', unsafe_allow_html=True)
    tech_cols = st.columns(3, gap="medium")
    tech = [
        ("Orange Data Mining", "Used to build and evaluate the image-classification models."),
        ("SqueezeNet", "Converts each leaf image into numerical image features (embeddings)."),
        ("Support Vector Machine", "Classifies the extracted features into one of the classes learned for that crop."),
    ]
    for col, (name, detail) in zip(tech_cols, tech):
        with col:
            st.markdown(f'<div class="about-panel"><h3>{name}</h3><p>{detail}</p></div>', unsafe_allow_html=True)
    st.markdown("")
    st.markdown('<div class="tip-caution"><strong>Understanding the result:</strong> A model probability, when displayed, is not the same as test accuracy and is not a guarantee that the predicted category is correct. Performance can vary with image quality, field conditions and similarities between diseases.</div>', unsafe_allow_html=True)
    st.markdown('<div class="footer">PLANTCARE · Orange Image Embedding with SqueezeNet and crop-specific SVMs</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "FAQs":
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">🌿</div><div><div class="brand-name">PLANTCARE</div><div class="brand-sub">Help and common questions</div></div></div>
        <div class="page-hero"><div class="eyebrow">Need a hand?</div><div class="heading">Frequently asked questions.</div><div class="copy">Quick answers about image uploads, supported crops, predictions and reports.</div></div>""",
        unsafe_allow_html=True,
    )
    faq_items = [
        ("Which crops does PLANTCARE support?", "The current app supports corn, tomato, bell pepper and potato. You can select the crop yourself or choose “I don't know” to request automatic crop identification. If the identifier is uncertain, the app asks you to choose manually."),
        ("Which image formats can I upload?", "JPG, JPEG and PNG images are supported."),
        ("How do I get a useful result?", "Use a clear, well-lit photograph with the leaf in focus. Avoid blur, strong glare and heavy editing. The Photo Guide page has more suggestions."),
        ("How does PLANTCARE make a prediction?", "The app checks the upload with a leaf validator, performs a crop-identification check, extracts SqueezeNet image features and sends those features to the selected crop-specific SVM."),
        ("Does the probability show the model's accuracy?", "No. A displayed probability is a model output for that particular image. It is not the same as measured accuracy, precision, recall or F1-score from an evaluation dataset."),
        ("Can PLANTCARE identify every plant disease?", "No. It can only choose among the categories represented in the relevant model's training labels. An unfamiliar disease or a non-disease problem may not be recognised correctly."),
        ("Why might a prediction be wrong?", "Different diseases can look alike. Lighting, background, image angle, blur, crop selection and real-world conditions can also affect classification."),
        ("Can I review previous scans?", "The Scan History page keeps up to 20 recent predictions in the active app session. It is temporary and is not a permanent account record."),
        ("Can I compare two leaf photographs?", "The Compare Photos page places two images side by side for visual review. It does not decide which image is diseased."),
        ("Can I download the result?", "After a prediction completes, use the Download prediction as PDF button below the result to save a screening report."),
        ("Is the result a confirmed diagnosis?", "No. PLANTCARE is an educational screening prototype. Check the plant and seek advice from a qualified agricultural professional before making treatment decisions."),
        ("Are uploaded photographs added to the training dataset?", "No. The prediction code does not add uploaded photographs to the training dataset. Dataset updates and model retraining are handled separately by the project team."),
    ]
    for question, answer in faq_items:
        with st.expander(question, expanded=False):
            st.write(answer)
    st.markdown('<div class="footer">PLANTCARE · Help centre</div>', unsafe_allow_html=True)
    st.stop()

elif current_page == "About PlantCare":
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
        ("01 · Upload", "Choose a crop or request automatic crop identification, then add a clear leaf photograph."),
        ("02 · Validate", "The image validator checks whether the upload is a supported leaf."),
        ("03 · Classify", "The crop identifier checks the crop; the matching specialist disease model analyses the image."),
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

    st.markdown('<div class="section-eyebrow">Technology and approach</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">How the classification system is built</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">The project uses Orange Data Mining for model development. SqueezeNet extracts image features, and crop-specific SVM classifiers assign an image to one of the supported categories.</div>',
        unsafe_allow_html=True,
    )
    method_cols = st.columns(3, gap="medium")
    method_cards = [
        ("🧩", "Image features", "SqueezeNet converts an uploaded leaf image into a numerical feature representation."),
        ("🌾", "Crop-specific models", "A specialist SVM is selected for the crop being analysed."),
        ("📊", "Evaluation", "Models are assessed with held-out data. Evaluation scores should be reported separately from per-image probabilities."),
    ]
    for col, (icon, heading, detail) in zip(method_cols, method_cards):
        with col:
            st.markdown(f'<div class="learn-card"><div class="card-icon">{icon}</div><div class="card-title">{heading}</div><div class="card-copy">{detail}</div></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="about-note">PLANTCARE is an AI-based screening prototype, not a confirmed agricultural diagnosis. It can make mistakes, particularly when images differ from the training data or when symptoms overlap. Verify symptoms and seek qualified agricultural advice before making treatment decisions.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer">PLANTCARE · A student project on image-based plant disease classification</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# -----------------------------------------------------------------------------
# Homepage hero and quick-access workspace
st.markdown(
    """
    <div class="home-hero">
      <div>
        <div class="home-hero-kicker">Plant health · image-based screening</div>
        <div class="home-hero-title">Better insight for<br><em>healthier crops.</em></div>
        <div class="home-hero-copy">Upload a clear leaf photograph to receive an AI-assisted screening category for corn, tomato, bell pepper or potato. Explore symptoms, learn how the system works and keep track of recent scans.</div>
        <div class="home-hero-tags">
          <span class="home-hero-tag">4 supported crops</span>
          <span class="home-hero-tag">Leaf image validation</span>
          <span class="home-hero-tag">SqueezeNet + SVM</span>
          <span class="home-hero-tag">PDF reports</span>
        </div>
      </div>
      <div class="home-hero-art">
        <div class="hero-art-disc"><div class="hero-art-leaf">🌿</div></div>
        <div class="hero-art-chip top"><strong>🌽 Crop-aware</strong><small>Specialist model selection</small></div>
        <div class="hero-art-chip bottom"><strong>🍃 Leaf screening</strong><small>Image validation first</small></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="quick-heading">Explore PlantCare</div>', unsafe_allow_html=True)
st.markdown('<div class="quick-copy">Jump straight to the tools and information you need.</div>', unsafe_allow_html=True)
_quick_actions = [
    ("🔍", "Disease detection", "Upload a leaf photograph and start a screening.", "Disease Detection", "Open detector"),
    ("🌱", "Crop explorer", "Browse the four supported crops and their categories.", "Crop Explorer", "Explore crops"),
    ("📚", "Disease library", "Read symptom notes for supported categories.", "Disease Library", "Browse diseases"),
    ("🕘", "Recent scans", "Review predictions from this active session.", "Scan History", "View history"),
]
_quick_cols = st.columns(4, gap="medium")
for _index, (_icon, _title, _description, _destination, _button_label) in enumerate(_quick_actions):
    with _quick_cols[_index]:
        st.markdown(
            f'<div class="quick-card"><div class="quick-card-icon">{_icon}</div><div class="quick-card-title">{html_escape(_title)}</div><div class="quick-card-copy">{html_escape(_description)}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="quick-action-row">', unsafe_allow_html=True)
        st.button(
            _button_label + " →",
            key=f"plantcare_quick_{_index}",
            use_container_width=True,
            on_click=navigate_to_page,
            args=(_destination,),
        )
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# Upload and preparation workspace
# -----------------------------------------------------------------------------
st.markdown('<div class="section-eyebrow">01 · Image analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Start with a leaf photograph</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-copy">Select the crop yourself or let PlantCare identify it, then upload a clear leaf image. Cropping is optional.</div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    # Default to automatic crop identification. Migrate older session state
    # that still contains the removed "Select crop" placeholder.
    if st.session_state.get("plantcare_selected_crop") in (None, "Select crop"):
        st.session_state["plantcare_selected_crop"] = AUTO_CROP_OPTION
    elif st.session_state.get("plantcare_selected_crop") not in CROP_OPTIONS:
        st.session_state["plantcare_selected_crop"] = AUTO_CROP_OPTION
    selected_crop = st.selectbox(
        "Which crop is in the photograph?",
        CROP_OPTIONS,
        key="plantcare_selected_crop",
        help="Choose the crop shown in the photograph, or select ‘I don't know’ to let the crop identifier suggest one automatically.",
    )
    if selected_crop == AUTO_CROP_OPTION:
        st.caption(
            "PlantCare will identify one of its four supported crops first. "
            "If the crop identifier is uncertain, it will ask you to choose manually."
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
        _quality = image_quality_assessment(original_image)
        _q1, _q2 = st.columns(2)
        _q1.metric("Lighting", str(_quality["lighting"]))
        _q2.metric("Focus hint", str(_quality["focus_hint"]))
        st.caption("Automatic photo checks are rough hints only; they do not verify a disease or guarantee model performance.")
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


    for note in quality_notes:
        st.warning(note)

    # Include the chosen crop and the actual framed image in the fingerprint. This
    # keeps the latest prediction visible across Streamlit reruns, but hides it when
    # the user changes the image, crop selection or manual crop.
    fingerprint_hasher = hashlib.sha256()
    fingerprint_hasher.update(image_bytes)
    fingerprint_hasher.update(repr(prediction_image.size).encode("utf-8"))
    fingerprint_hasher.update(prediction_image.convert("RGB").tobytes())
    fingerprint_hasher.update(selected_crop.encode("utf-8"))
    image_fingerprint = fingerprint_hasher.hexdigest()

    detect_col, clear_col = st.columns([1, 0.32])
    with detect_col:
        detect_clicked = st.button(
            "🌿  Detect disease",
            type="primary",
            use_container_width=True,
            key="plantcare_detect_disease",
        )
    with clear_col:
        st.button(
            "Clear",
            use_container_width=True,
            on_click=clear_uploaded_image,
            key="plantcare_clear_upload",
        )

    if detect_clicked:
        st.session_state.pop("plantcare_last_result", None)
        st.session_state.pop("plantcare_last_error", None)
        try:
            with st.spinner("Checking the image and preparing the PLANTCARE prediction..."):
                embedder = load_embedder()
                validator = load_validator()
                is_supported_leaf, validator_label = predict_supported_leaf(
                    prediction_image, validator, embedder
                )

            if not is_supported_leaf:
                st.session_state["plantcare_last_error"] = {
                    "fingerprint": image_fingerprint,
                    "message": (
                        "Image not accepted. The image validator classified this upload as "
                        "Not Supported, so disease detection was not run. Upload a clear "
                        "photograph of a corn, tomato, bell pepper or potato leaf. The validator "
                        "can make mistakes, so try a clearer image if you believe this is a supported leaf."
                    ),
                }
            else:
                with st.spinner("Identifying the crop and running its disease classifier..."):
                    crop_check = crop_identifier_summary(prediction_image, embedder)
                    effective_crop = selected_crop
                    crop_message = None
                    crop_message_type = "info"
                    auto_crop_detection = selected_crop == AUTO_CROP_OPTION
                    crop_selection_error = None

                    if auto_crop_detection:
                        # Automatic mode only proceeds when the crop identifier has
                        # a strong probability and a clear margin over its runner-up.
                        if crop_check is None:
                            crop_selection_error = (
                                "PlantCare could not identify this crop from the image. "
                                "Please select Corn, Tomato, Bell Pepper or Potato manually and try again."
                            )
                        else:
                            suggested_crop = crop_check["crop"]
                            crop_confidence = crop_check["probability"]
                            crop_margin = crop_check["margin"]
                            if crop_confidence is None or crop_margin is None:
                                crop_selection_error = (
                                    f"The crop identifier suggests {suggested_crop}, but it could not "
                                    "provide a usable certainty estimate. Please select the crop manually "
                                    "before running disease detection."
                                )
                            elif crop_confidence < 0.80 or crop_margin < 0.25:
                                crop_selection_error = (
                                    f"Automatic crop identification is uncertain. The model suggests "
                                    f"{suggested_crop} ({crop_confidence:.1%} model probability), "
                                    f"but the result is not strong enough to choose a specialist safely. "
                                    "Please select the crop manually and try again."
                                )
                            else:
                                effective_crop = suggested_crop
                                crop_message = (
                                    f"Crop automatically identified as {suggested_crop} "
                                    f"({crop_confidence:.1%} crop-model probability)."
                                )
                                crop_message_type = "success"
                    elif crop_check is None:
                        crop_message = (
                            "The crop identifier could not map this image to a supported crop. "
                            "The crop you selected will be used; please verify it."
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
                            crop_message = (
                                f"Crop selection corrected: you selected {selected_crop}, but "
                                f"the crop identifier predicts {suggested_crop} "
                                f"({crop_confidence:.1%} model probability). The {suggested_crop} "
                                "disease model will be used."
                            )
                            crop_message_type = "warning"
                        elif suggested_crop != selected_crop:
                            probability_text = (
                                f" ({crop_confidence:.1%} model probability)"
                                if crop_confidence is not None else ""
                            )
                            crop_message = (
                                f"The crop identifier suggests {suggested_crop}{probability_text}, "
                                f"while you selected {selected_crop}. The disagreement is not "
                                "strong enough to change models automatically; double-check your selection."
                            )
                            crop_message_type = "warning"
                        elif crop_confidence is not None:
                            crop_message = (
                                f"Crop check agrees: {selected_crop} "
                                f"({crop_confidence:.1%} model probability)."
                            )
                            crop_message_type = "success"
                        else:
                            crop_message = (
                                f"Crop identifier predicts {suggested_crop}; probability output is unavailable."
                            )

                    if crop_selection_error:
                        st.session_state["plantcare_last_error"] = {
                            "fingerprint": image_fingerprint,
                            "message": crop_selection_error,
                        }
                    else:
                        model = load_disease_model(effective_crop)
                        predicted_label, predicted_crop = predict_label(
                            prediction_image, model, embedder
                        )
                        probabilities = model_probabilities(prediction_image, model, embedder)
                        disease_info = disease_information(predicted_label)

                if not crop_selection_error:
                    image_buffer = io.BytesIO()
                    report_image = prediction_image.convert("RGB").copy()
                    report_image.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                    report_image.save(image_buffer, format="JPEG", quality=86, optimize=True)
                    st.session_state["plantcare_last_result"] = {
                        "fingerprint": image_fingerprint,
                        "selected_crop": selected_crop,
                        "effective_crop": effective_crop,
                        "auto_crop_detection": auto_crop_detection,
                        "crop_check": crop_check,
                        "crop_message": crop_message,
                        "crop_message_type": crop_message_type,
                        "predicted_label": predicted_label,
                        "predicted_crop": predicted_crop,
                        "probabilities": probabilities,
                        "disease_info": disease_info,
                        "image_bytes": image_buffer.getvalue(),
                        "filename": uploaded_file.name,
                        "generated_at": datetime.now().astimezone().strftime("%d %B %Y, %I:%M %p %Z"),
                    }
                    _history = st.session_state.setdefault("plantcare_scan_history", [])
                    _history_item = dict(st.session_state["plantcare_last_result"])
                    _history_item["probability"] = (
                        probabilities.get(predicted_label) if probabilities and predicted_label in probabilities else None
                    )
                    if not any(item.get("fingerprint") == image_fingerprint for item in _history):
                        _history.insert(0, _history_item)
                        del _history[20:]
        except FileNotFoundError as exc:
            st.session_state["plantcare_last_error"] = {
                "fingerprint": image_fingerprint,
                "message": str(exc),
            }
        except Exception as exc:
            st.session_state["plantcare_last_error"] = {
                "fingerprint": image_fingerprint,
                "message": f"Prediction failed: {exc}. Check that the saved Orange models are beside app.py and that the installed package versions match the models.",
            }

    last_error = st.session_state.get("plantcare_last_error")
    if last_error and last_error.get("fingerprint") == image_fingerprint:
        st.markdown("---")
        st.markdown('<div class="section-eyebrow">02 · Image validation</div>', unsafe_allow_html=True)
        st.error(last_error["message"])

    result = st.session_state.get("plantcare_last_result")
    if result and result.get("fingerprint") == image_fingerprint:
        st.markdown("---")
        st.markdown('<div class="section-eyebrow">02 · Image validation</div>', unsafe_allow_html=True)
        st.success("Image passed the supported-leaf check.")
        crop_message = result.get("crop_message")
        if crop_message:
            message_type = result.get("crop_message_type", "info")
            getattr(st, message_type if message_type in {"info", "warning", "success"} else "info")(crop_message)
        st.info(f"Using the **{result['effective_crop']}** specialist disease model.")

        st.markdown('<div class="section-eyebrow">03 · Model result</div>', unsafe_allow_html=True)
        predicted_label = result["predicted_label"]
        effective_crop = result["effective_crop"]
        probabilities = result.get("probabilities")
        predicted_crop = result.get("predicted_crop")
        is_healthy = "healthy" in predicted_label.lower()
        status_text = "Healthy category predicted" if is_healthy else "Disease category predicted"
        _crop_result_caption = (
            f"Crop used: {effective_crop} · automatically identified"
            if result.get("auto_crop_detection")
            else f"Crop used: {effective_crop} (user selected: {result['selected_crop']})"
        )
        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-label">{html_escape(status_text)}</div>
              <div class="result-value">{html_escape(pretty_label(predicted_label))}</div>
              <div style="color:#6b7e71;font-size:.88rem;">{html_escape(_crop_result_caption)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if predicted_crop is not None and predicted_crop != effective_crop:
            st.warning(
                "The specialist model's label contains a different crop name than the crop "
                "identifier selected. Please verify the model file and class labels before relying on this result."
            )

        probability = None
        if probabilities is not None and predicted_label in probabilities:
            probability = probabilities[predicted_label]
            metric_col, note_col = st.columns([0.34, 0.66], vertical_alignment="center")
            with metric_col:
                st.metric("Model probability", f"{probability:.1%}")
            with note_col:
                st.progress(probability)
                st.caption("Model probability is not measured accuracy or a guarantee of correctness.")
            if probability < 0.7:
                st.warning("Low model probability. Try a clearer photo and verify the result.")
        else:
            st.caption("Confidence unavailable: this model did not return usable probabilities.")

        info = result["disease_info"]
        st.markdown('<div class="section-eyebrow">04 · Learn about the result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{html_escape(info["heading"])}</div>', unsafe_allow_html=True)
        st.markdown(
            "<div class='section-copy'>General educational information related to the predicted class. "
            "Symptoms can overlap, so use this as a starting point for checking the plant.</div>",
            unsafe_allow_html=True,
        )
        overview_col, signs_col = st.columns(2, gap="large")
        with overview_col:
            st.markdown("**What this category means**")
            st.write(info["overview"])
        with signs_col:
            st.markdown("**Signs to compare**")
            st.write(info["signs"])
        st.markdown("**Suggested next step**")
        st.write(info["next_step"])
        st.info(
            "PLANTCARE is an educational screening prototype, not a confirmed diagnosis. "
            "Confirm symptoms with a qualified local agricultural professional before making treatment decisions."
        )

        report_data = {
            "selected_crop": (
                "Automatic identification" if result.get("auto_crop_detection") else result["selected_crop"]
            ),
            "effective_crop": effective_crop,
            "crop_identifier": result["crop_check"]["crop"] if result.get("crop_check") else "Unavailable",
            "pretty_label": pretty_label(predicted_label),
            "probability": probability,
            "disease_info": info,
            "image_bytes": result.get("image_bytes"),
            "filename": result.get("filename", "Uploaded image"),
            "generated_at": result.get("generated_at", "Not recorded"),
        }
        try:
            pdf_bytes = create_pdf_report(report_data)
            st.download_button(
                "📄  Download prediction as PDF",
                data=pdf_bytes,
                file_name=f"PLANTCARE_{effective_crop.replace(' ', '_')}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"plantcare_pdf_{image_fingerprint[:12]}",
            )
        except ImportError:
            st.error(
                "PDF export needs ReportLab. Add `reportlab>=4.2,<5` to your existing requirements.txt, then redeploy."
            )
        except Exception as exc:
            st.error(f"The prediction is available above, but the PDF could not be generated: {exc}")

        st.success("Prediction completed. This result will remain visible while this image and crop selection stay the same.")

else:
    st.markdown(
        "<div class='soft-card'><div class='mini-label'>Ready when you are</div><div class='mini-value'>Upload a leaf image to begin</div><p style='color:#718077;margin-bottom:0;font-size:.88rem;'>Choose one of the four supported crops, or let PlantCare identify it automatically, then add a JPG or PNG photograph.</p></div>",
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
