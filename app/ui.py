import base64
import io

import gradio as gr
from PIL import Image

from app.detector import ARTIFACTS_DIR


def build_ui(state):
    categories = sorted(p.stem.removeprefix("patchcore_") for p in ARTIFACTS_DIR.glob("patchcore_*.pt"))

    def inspect(image, category):
        if image is None:
            raise gr.Error("Upload an image first.")

        result = state["detector"].predict(image, category)   # same logic as /predict
        heatmap = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))

        if result["verdict"] == "GOOD":
            title = "## ✅ GOOD: no defect detected"
        else:
            title = "## ❌ DEFECTIVE: check the red areas"
        status = f"{title}\nScore: **{result['anomaly_score']}** (threshold: {result['threshold']})"
        return status, heatmap

    with gr.Blocks(title="Defect Inspection") as demo:
        gr.Markdown("# Defect Inspection\nUpload a product photo to check it.")
        category = gr.Dropdown(categories, value=categories[0], label="Product")
        image = gr.Image(type="pil", label="Product photo")
        button = gr.Button("Inspect", variant="primary")
        status = gr.Markdown()
        output = gr.Image(label="Result", interactive=False)

        button.click(inspect, inputs=[image, category], outputs=[status, output])

    return demo
