
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

from utils import (
    load_models,
    load_dataset,
    get_dataset_scan,
    get_expert_annotation,
    segment_image,
    evaluate_prediction
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RetinaSeg | OCT Segmentation",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ RetinaSeg")
st.subheader("GMM + MRF Based Retinal Fluid Segmentation")

st.markdown(
    """
    An interactive OCT image segmentation system using
    Gaussian Mixture Models (GMM), Markov Random Fields (MRF),
    and Graph Cut optimization.
    """
)

st.divider()


# --------------------------------------------------
# LOAD MODELS AND DATASET
# --------------------------------------------------

@st.cache_resource
def get_models():
    return load_models()


@st.cache_resource
def get_dataset():
    return load_dataset()


try:
    with st.spinner("Loading trained models..."):
        fluid_gmm, nonfluid_gmm, fluid_prior, nonfluid_prior = get_models()

    st.success("Trained GMM models loaded successfully.")

except Exception as error:
    st.error(f"Could not load models: {error}")
    st.stop()


# --------------------------------------------------
# INPUT MODE
# --------------------------------------------------

st.header("1. Select OCT Image")

input_mode = st.radio(
    "Choose how you want to provide an image:",
    ["Browse Dataset", "Upload Image"],
    horizontal=True
)

image = None
expert_mask = None
image_description = ""
annotation_description = "No expert annotation"


# --------------------------------------------------
# DATASET BROWSER
# --------------------------------------------------

if input_mode == "Browse Dataset":

    try:
        with st.spinner("Loading OCT dataset..."):
            subjects, expert1, expert2 = get_dataset()

        col1, col2 = st.columns(2)

        with col1:
            subject_number = st.selectbox(
                "Select Subject",
                list(range(1, subjects.shape[1] + 1))
            )

        subject_volume = np.asarray(
            subjects[0, subject_number - 1]
        )

        with col2:
            scan_number = st.selectbox(
                "Select Scan",
                list(range(1, subject_volume.shape[2] + 1))
            )

        image = get_dataset_scan(
            subjects,
            subject_number - 1,
            scan_number - 1
        )

        image_description = (
            f"Subject {subject_number}, Scan {scan_number}"
        )

        annotation_choice = st.selectbox(
            "Expert annotation",
            ["None", "Expert 1", "Expert 2"]
        )

        if annotation_choice == "Expert 1":
            expert_mask = get_expert_annotation(
                expert1,
                subject_number - 1,
                scan_number - 1
            )
            annotation_description = "Expert 1"

        elif annotation_choice == "Expert 2":
            expert_mask = get_expert_annotation(
                expert2,
                subject_number - 1,
                scan_number - 1
            )
            annotation_description = "Expert 2"

        st.caption(
            "Dataset browser: 24 subjects × 25 scans. "
            "Predictions on this screen are not automatically "
            "independent test evaluations."
        )

    except Exception as error:
        st.error(f"Could not load selected scan: {error}")
        st.stop()


# --------------------------------------------------
# UPLOAD IMAGE
# --------------------------------------------------

else:

    uploaded_file = st.file_uploader(
        "Upload a grayscale OCT image",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
    )

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert("L")
            image = np.asarray(pil_image)
            image_description = uploaded_file.name

            st.info(
                "Uploaded image mode: prediction only. "
                "Metrics require a matching expert annotation."
            )

        except Exception as error:
            st.error(f"Could not read uploaded image: {error}")
            st.stop()


# --------------------------------------------------
# RUN SEGMENTATION
# --------------------------------------------------

if image is not None:

    st.divider()
    st.header("2. Run Segmentation")

    st.write(f"**Selected image:** {image_description}")
    st.write(f"**Image dimensions:** {image.shape[1]} × {image.shape[0]}")

    run_button = st.button(
        "🚀 Run GMM + MRF Segmentation",
        type="primary",
        use_container_width=True
    )

    if run_button:

        try:
            with st.spinner(
                "Detecting retinal tissue and running Graph Cut... "
                "This may take a little while."
            ):
                result = segment_image(
                    image,
                    fluid_gmm,
                    nonfluid_gmm,
                    fluid_prior,
                    nonfluid_prior
                )

            st.session_state["segmentation_result"] = result
            st.session_state["segmentation_image_key"] = image_description
            st.session_state["segmentation_annotation"] = annotation_description
            st.session_state["segmentation_expert"] = expert_mask

            st.success("Segmentation completed successfully!")

        except Exception as error:
            st.error(f"Segmentation failed: {error}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

result = st.session_state.get("segmentation_result")

if (
    result is not None
    and st.session_state.get("segmentation_image_key") == image_description
):

    st.divider()
    st.header("3. Segmentation Results")

    original = result["original"]
    tissue_mask = result["tissue_mask"]
    probability = result["probability"]
    prediction = result["prediction"]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original OCT Image")
        st.image(
            original,
            clamp=True,
            use_container_width=True,
            caption="Normalized OCT image"
        )

    with col2:
        st.subheader("Retinal Tissue Mask")
        st.image(
            tissue_mask.astype(np.uint8) * 255,
            clamp=True,
            use_container_width=True,
            caption="Detected retinal tissue region"
        )

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("GMM Fluid Probability")
        fig, ax = plt.subplots()
        im = ax.imshow(probability, cmap="jet", vmin=0, vmax=1)
        ax.set_title("Fluid Probability Map")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)

    with col4:
        st.subheader("Final MRF Prediction")
        st.image(
            prediction.astype(np.uint8) * 255,
            clamp=True,
            use_container_width=True,
            caption="White = predicted fluid, Black = non-fluid"
        )

    # --------------------------------------------------
    # OVERLAY
    # --------------------------------------------------

    st.subheader("Prediction Overlay")

    overlay = np.stack(
        [original, original, original],
        axis=-1
    )

    fluid_pixels = prediction == 1

    overlay[fluid_pixels, 0] = 1.0
    overlay[fluid_pixels, 1] = 0.0
    overlay[fluid_pixels, 2] = 0.0

    st.image(
        overlay,
        clamp=True,
        use_container_width=True,
        caption="Red regions indicate predicted retinal fluid"
    )

    # --------------------------------------------------
    # EXPERT COMPARISON AND METRICS
    # --------------------------------------------------

    current_expert = st.session_state.get("segmentation_expert")
    current_annotation = st.session_state.get(
        "segmentation_annotation",
        "No expert annotation"
    )

    if current_expert is not None:

        if np.any(current_expert):

            st.divider()
            st.header("4. Expert Annotation Comparison")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader(current_annotation)
                st.image(
                    current_expert.astype(np.uint8) * 255,
                    clamp=True,
                    use_container_width=True,
                    caption="Expert fluid annotation"
                )

            with col2:
                st.subheader("Prediction vs Expert")

                comparison = np.zeros(
                    (*prediction.shape, 3),
                    dtype=np.float32
                )

                # Green: correct fluid prediction
                true_positive = (
                    (prediction == 1) & current_expert
                )

                # Red: false positive
                false_positive = (
                    (prediction == 1) & (~current_expert)
                )

                # Blue: missed expert fluid
                false_negative = (
                    (prediction == 0) & current_expert
                )

                comparison[true_positive] = [0, 1, 0]
                comparison[false_positive] = [1, 0, 0]
                comparison[false_negative] = [0, 0, 1]

                st.image(
                    comparison,
                    clamp=True,
                    use_container_width=True,
                    caption=(
                        "Green = correct, Red = false positive, "
                        "Blue = missed fluid"
                    )
                )

            dice, iou, precision, recall, pred_count, expert_count = (
                evaluate_prediction(
                    prediction,
                    current_expert,
                    tissue_mask
                )
            )

            st.subheader("Evaluation Metrics")

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric("Dice Score", f"{dice:.4f}")
            metric2.metric("IoU Score", f"{iou:.4f}")
            metric3.metric("Precision", f"{precision:.4f}")
            metric4.metric("Recall", f"{recall:.4f}")

            st.write(f"**Predicted fluid pixels:** {pred_count:,}")
            st.write(f"**Expert fluid pixels:** {expert_count:,}")

        else:
            st.warning(
                "The selected expert annotation contains no fluid pixels. "
                "Metrics are not displayed for this scan."
            )

    else:
        st.info(
            "No expert annotation selected. "
            "Only segmentation predictions are displayed."
        )

    # --------------------------------------------------
    # DOWNLOAD PREDICTION
    # --------------------------------------------------

    st.divider()
    st.header("5. Download Result")

    output = io.BytesIO()

    prediction_image = Image.fromarray(
        prediction.astype(np.uint8) * 255
    )

    prediction_image.save(output, format="PNG")

    st.download_button(
        label="⬇️ Download Segmentation Mask",
        data=output.getvalue(),
        file_name="retinaseg_prediction.png",
        mime="image/png",
        use_container_width=True
    )


