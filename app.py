"""RetinaGuard AI as a single Gradio app for Hugging Face Spaces.

Upload a fundus image, choose a model, and see the diabetic retinopathy grade,
confidence, other-abnormality result, and Grad-CAM explanation.
"""

import base64
import io
import os
import sys
from pathlib import Path

# ZeroGPU lends a GPU only during calls to functions marked with @spaces.GPU.
# Inference runs on the CPU.
os.environ.setdefault("RETINAGUARD_DEVICE", "cpu")

# The spaces package patches torch when it is imported, so import it first.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.inference import InferenceError, RetinaGuardService  # noqa: E402
from app.models import DEFAULT_MODEL, GRADE_LABELS, MODEL_REGISTRY, load_checkpoint  # noqa: E402

CONFIDENCE_THRESHOLD = 0.75
OTHER_THRESHOLD = 0.5
SAMPLE_IMAGE = BACKEND / "test_images" / "fundus_sample.png"

service = RetinaGuardService(torch.device("cpu"))
service.load(load_checkpoint)

MODEL_CHOICES = [
    (f"{spec['label']} · QWK {spec['validation_qwk']:.4f}", model_id)
    for model_id, spec in MODEL_REGISTRY.items()
    if model_id in service.models
]

if spaces is not None:

    @spaces.GPU(duration=1)
    def _zerogpu_probe():
        """Never called by users. ZeroGPU requires one decorated function at startup."""
        return "ok"


def decode_data_url(data_url):
    if not data_url:
        return None
    encoded = data_url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")


def percent(value):
    return f"{value * 100:.1f}%"


def analyse(image_path, model_id):
    if not image_path:
        raise gr.Error("Upload a fundus image before analysing.")

    path = Path(image_path)
    try:
        result = service.predict(
            image_bytes=path.read_bytes(),
            filename=path.name,
            model_id=model_id or DEFAULT_MODEL,
            conf_threshold=CONFIDENCE_THRESHOLD,
            other_threshold=OTHER_THRESHOLD,
            include_images=True,
        )
    except InferenceError as exc:
        raise gr.Error(str(exc)) from exc

    if result["decision"] == "ABSTAIN":
        heading = "### Abstain: low confidence"
        detail = (
            f"The model's closest grade was **Grade {result['predicted_grade']}: "
            f"{result['predicted_grade_label']}**, with confidence below "
            f"{percent(result['confidence_threshold'])}."
        )
    else:
        heading = f"### Grade {result['dr_grade']}: {result['dr_grade_label']}"
        detail = ""

    other_status = "Flagged" if result["other_abnormality_flag"] else "Not flagged"
    quality = result["image_quality"]
    quality_text = (
        "No brightness or blur issue was detected."
        if quality["acceptable"]
        else " ".join(quality["issues"])
    )

    lines = [
        heading,
        "",
        result["recommendation"],
        "",
        detail,
        "",
        f"**Model:** {result['model_label']}",
        "",
        f"**Confidence:** {percent(result['confidence'])} "
        f"(abstains below {percent(result['confidence_threshold'])})",
        "",
        f"**Other retinal abnormality:** {other_status}, "
        f"probability {percent(result['other_abnormality_prob'])}",
        "",
        f"**Image quality:** {quality_text}",
    ]
    if not result["gradcam_available"]:
        lines += ["", "The Grad-CAM explanation could not be generated for this image."]

    if result["class_probabilities"]:
        probabilities = {
            f"{grade} · {GRADE_LABELS[int(grade)]}": value
            for grade, value in result["class_probabilities"].items()
        }
    else:
        probabilities = {
            key.replace("grade_above_", "Grade above "): value
            for key, value in result["coral_threshold_probabilities"].items()
        }

    gallery = [
        (decode_data_url(result.get("original_image")), "Original"),
        (decode_data_url(result.get("gradcam_overlay")), "Grad-CAM"),
    ]
    if result.get("heatmap"):
        gallery.append((decode_data_url(result["heatmap"]), "Heatmap"))
    gallery = [(image, label) for image, label in gallery if image is not None]

    return "\n".join(lines), probabilities, gallery


# Keep the blue and white appearance when the visitor's browser prefers dark mode.
HEAD = """
<script>
  const pageUrl = new URL(window.location.href);
  if (pageUrl.searchParams.get("__theme") !== "light") {
    pageUrl.searchParams.set("__theme", "light");
    window.location.replace(pageUrl.href);
  }
</script>
"""

CSS = """
.gradio-container { max-width: 1100px !important; margin: auto !important; }
#analyse-button { background: #1d4ed8 !important; border-color: #1d4ed8 !important; color: white !important; }
"""

with gr.Blocks(title="RetinaGuard AI") as demo:
    gr.Markdown(
        "# RetinaGuard AI\n"
        "### Diabetic retinopathy screening\n\n"
        "Upload a colour fundus photograph to see a diabetic retinopathy grade, "
        "the model's confidence, and a Grad-CAM view of the regions that influenced the result."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                type="filepath",
                sources=["upload"],
                label="Fundus image",
                height=360,
            )
            model_input = gr.Dropdown(
                choices=MODEL_CHOICES,
                value=DEFAULT_MODEL if DEFAULT_MODEL in service.models else None,
                label="Model",
            )
            analyse_button = gr.Button("Analyse image", variant="primary", elem_id="analyse-button")
            if SAMPLE_IMAGE.is_file():
                gr.Examples(
                    examples=[[str(SAMPLE_IMAGE), DEFAULT_MODEL]],
                    inputs=[image_input, model_input],
                    label="Sample image",
                )

        with gr.Column():
            result_output = gr.Markdown(
                "**No result yet.** Upload a fundus image and select **Analyse image**."
            )
            probability_output = gr.Label(label="Probabilities", num_top_classes=5)

    gallery_output = gr.Gallery(
        label="Original, Grad-CAM, and heatmap",
        columns=3,
        height=360,
        object_fit="contain",
    )

    gr.Markdown(
        "RetinaGuard AI is a screening aid for research and demonstration. "
        "It is not a medical diagnosis. Results should be reviewed by a qualified eye-care professional."
    )

    if spaces is not None:
        probe_button = gr.Button(visible=False)
        probe_button.click(_zerogpu_probe, inputs=None, outputs=None)

    outputs = [result_output, probability_output, gallery_output]
    analyse_button.click(analyse, inputs=[image_input, model_input], outputs=outputs)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CSS,
        head=HEAD,
        ssr_mode=False,
    )
