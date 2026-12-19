import base64
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, Response
from PIL import Image, UnidentifiedImageError

from app.detector import Detector
import gradio as gr
from app.ui import build_ui

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = Detector()      # load the model once, when the server starts
    yield
    state.clear()


app = FastAPI(
    title="Industrial Defect Detection API",
    description="Upload a product image and get GOOD / DEFECTIVE with an anomaly heatmap.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}




@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/model_info")
def model_info():
    det = state["detector"]
    return {
        "model": "PatchCore-style anomaly detection (ResNet18 features + patch memory bank)",
        "task": "industrial defect detection",
        "dataset": "MVTec AD",
        "categories": {name: {"threshold": round(a["threshold"], 4)} for name, a in det.categories.items()},
    }


@app.post("/predict")
def predict(file: UploadFile = File(...), category: str = Form("bottle")):
    det = state["detector"]
    if category not in det.categories:
        raise HTTPException(status_code=404, detail=f"Unknown category. Available: {list(det.categories)}")
    try:
        image = Image.open(file.file)
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    return det.predict(image, category)


@app.post("/predict_image")
def predict_image(file: UploadFile = File(...), category: str = Form("bottle")):
    result = predict(file, category)                       # reuse the /predict function
    png_bytes = base64.b64decode(result["heatmap_png_base64"])
    headers = {
        "X-Verdict": result["verdict"],
        "X-Anomaly-Score": str(result["anomaly_score"]),
    }
    return Response(content=png_bytes, media_type="image/png", headers=headers)

app = gr.mount_gradio_app(app, build_ui(state), path="/ui")