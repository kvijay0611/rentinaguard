"""Hugging Face Gradio Space entry point for the RetinaGuard FastAPI backend.

A free Hugging Face account can run a Gradio Space on ZeroGPU. This file starts
the existing FastAPI application on port 7860, so the Vercel frontend can call
/api/health, /api/models, and /api/predict on the Space.
"""

import os
import sys
from pathlib import Path

# ZeroGPU lends a GPU only during calls to functions marked with @spaces.GPU.
# FastAPI requests run outside those calls, so inference stays on the CPU.
os.environ.setdefault("RETINAGUARD_DEVICE", "cpu")

# The spaces package patches torch when it is imported, so import it first.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import uvicorn

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.main import app as api  # noqa: E402

if spaces is not None:

    @spaces.GPU(duration=1)
    def _zerogpu_probe():
        """Never called by users. ZeroGPU requires one decorated function at startup."""
        return "ok"


with gr.Blocks(title="RetinaGuard AI") as demo:
    gr.Markdown(
        "# RetinaGuard AI\n\n"
        "This Space runs the screening API used by the RetinaGuard web app.\n\n"
        "- [API documentation](/docs)\n"
        "- [Service health](/api/health)\n"
        "- [Available models](/api/models)"
    )
    if spaces is not None:
        probe_button = gr.Button(visible=False)
        probe_button.click(_zerogpu_probe, inputs=None, outputs=None)

# ssr_mode=False keeps Gradio's Node proxy from intercepting the FastAPI routes.
app = gr.mount_gradio_app(api, demo, path="/", ssr_mode=False)


def report_zerogpu_startup():
    """Send the startup report that Gradio normally sends from Blocks.launch()."""
    if spaces is None:
        return
    try:
        from spaces.config import Config
        from spaces.zero import startup
    except ImportError:
        return
    if not Config.zero_gpu:
        return
    try:
        startup()
        print("ZeroGPU startup report sent")
    except Exception as exc:
        print(f"ZeroGPU startup report failed: {exc!r}")


if __name__ == "__main__":
    report_zerogpu_startup()
    uvicorn.run(app, host="0.0.0.0", port=7860)
