"""Streamlit demo: ask a question about a medical image.

Run from the repository root:  ``streamlit run app/app.py``
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import ui

REPO_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(show_spinner="Loading the model (first run downloads the pretrained weights)...")
def get_predictor(checkpoint: str, config_dir: str, num_beams: int):
    """Load once per server process and share across sessions."""
    from medvqa.inference.predictor import Predictor

    return Predictor.from_checkpoint(checkpoint, config_dir, num_beams=num_beams)


def render_sidebar(predictor) -> None:
    with st.sidebar:
        st.header("Model")
        if predictor is None:
            st.write("No model loaded.")
        else:
            info = predictor.description
            st.markdown(
                f"- **Vision:** `{info['vision']}`\n- **Question:** `{info['text']}`\n"
                f"- **Fusion:** bidirectional co-attention\n- **Generator:** `{info['generator']}`\n"
                f"- **Device:** `{info['device']}`"
            )
        with st.expander("Limitations", expanded=False):
            st.markdown(ui.LIMITATIONS)


def main() -> None:
    st.set_page_config(page_title="Med-VQA", page_icon="🩻", layout="wide")
    st.title("Medical Visual Question Answering")
    st.warning(ui.DISCLAIMER)

    settings = ui.load_settings(REPO_ROOT)
    predictor, error = None, None
    try:
        checkpoint = ui.resolve_checkpoint(settings)
        if checkpoint is None:
            error = (
                "No checkpoint configured. Set `MEDVQA_CHECKPOINT` to a fine-tuned `.pt` file, or "
                "`MEDVQA_HF_REPO` and `MEDVQA_HF_FILENAME` to download it (see docs/deployment.md)."
            )
        else:
            predictor = get_predictor(str(checkpoint), str(settings.config_dir), settings.num_beams)
    except Exception as exc:  # surface any loading problem instead of a stack trace
        error = f"The model could not be loaded: {exc}"
    render_sidebar(predictor)
    if error:
        st.error(error)
        st.stop()

    left, right = st.columns(2, gap="large")
    image = None
    with left:
        st.subheader("1. Image")
        upload = st.file_uploader("PNG or JPEG, up to 10 MB", type=["png", "jpg", "jpeg"])
        if upload is not None:
            try:
                image = ui.read_uploaded_image(upload.name, upload.getvalue())
                st.image(image, caption=upload.name, use_container_width=True)
            except ui.UploadError as exc:
                st.error(str(exc))
    with right:
        st.subheader("2. Question")
        st.session_state.setdefault("question", "")
        for example in ui.EXAMPLE_QUESTIONS:
            if st.button(example, key=f"ex-{example}"):
                st.session_state["question"] = example
        question = st.text_input("Ask about the image", key="question", max_chars=300)
        run = st.button("Analyse", type="primary", disabled=image is None or not question.strip())
        if run and image is not None:
            try:
                with st.spinner("Analysing..."):
                    prediction = predictor.answer(image, question)
                st.subheader("Answer")
                st.success(prediction.answer or "(empty answer)")
                st.caption(f"Generated in {prediction.seconds:.1f}s on {predictor.description['device']}.")
                if prediction.question_truncated:
                    st.info("The question was truncated to 300 characters.")
            except Exception as exc:
                st.error(f"Inference failed: {exc}")


main()
