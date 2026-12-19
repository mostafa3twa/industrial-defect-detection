# Industrial Defect Detection API

An end-to-end deep learning system that inspects product images and decides whether each item is **GOOD** or **DEFECTIVE**, then highlights the exact defect area on a heatmap. Served through **FastAPI**, with a **Gradio** web interface, and packaged with **Docker**.

**Docker Hub image:** [`mostafa3twa/defect-api`](https://hub.docker.com/r/mostafa3twa/defect-api)

---

## The Problem

In manufacturing, a small share of products leave the production line damaged: cracks, broken edges, contamination, and so on. Checking every item by eye is slow, expensive and inconsistent, and defective items that slip through cause returns, safety risks and damage to the brand.

Defects are also rare and unpredictable, so collecting thousands of labeled examples of every possible defect is usually unrealistic.

## The Solution

This project uses **anomaly detection**. The model learns what a *normal* product looks like using only good samples. At inference time, any region that looks different from normal is flagged as a defect.

For each uploaded image, the system returns:

1. A verdict: **GOOD** or **DEFECTIVE**
2. An **anomaly score** compared against a calibrated threshold
3. A **heatmap overlay** with the defective region marked in red

## Demo

**Web interface:** upload a product photo and press *Inspect*.

![Web interface](docs/interface-for-project/app.png)

**Example result:** a bottle with a broken rim is flagged as DEFECTIVE, and the damaged area is highlighted in red.

![Defective bottle detected](docs/interface-for-project/p2.png)

## How It Works

The approach follows PatchCore:

1. **Feature extraction:** a frozen, ImageNet-pretrained **ResNet18** extracts patch-level features from intermediate layers (layer2 and layer3).
2. **Memory bank:** features from defect-free training images are stored as a bank of "normal" patches (`artifacts/patchcore_bottle.pt`).
3. **Scoring:** for a new image, each patch is compared to its nearest neighbor in the memory bank. A large distance means the patch is unusual.
4. **Decision:** the maximum patch distance is the image's anomaly score. If it exceeds the threshold, the product is DEFECTIVE.
5. **Localization:** the distance map is smoothed and overlaid on the image, with red shown only where the error is above the threshold.

No defect labels are needed for training.

## Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision (ResNet18) |
| API | FastAPI, Uvicorn |
| Web UI | Gradio |
| Packaging | Docker |
| Dataset | MVTec AD (category: `bottle`) |

## Project Structure

```
defect-detection-api/
├── app/
│   ├── __init__.py
│   ├── detector.py        # PatchCore-style detector
│   ├── main.py            # FastAPI app and endpoints
│   └── ui.py              # Gradio interface
├── artifacts/
│   └── patchcore_bottle.pt  # trained memory bank + threshold
├── docs/
│   └── interface-for-project/  # screenshots used in this README
├── Dockerfile
├── requirements.txt
└── README.md
```

## Getting Started

### Option 1: Run from Docker Hub

```bash
docker run --rm -p 8000:8000 mostafa3twa/defect-api:latest
```

### Option 2: Build and run locally with Docker

```bash
docker build -t defect-api .
docker run --rm -p 8000:8000 defect-api
```

### Option 3: Run without Docker

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Once the server is running:

- Web UI: http://localhost:8000/ui
- Interactive API docs (Swagger): http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Server status |
| GET | `/model_info` | Model description, task, and per-category thresholds |
| POST | `/predict` | Image + category in, JSON out (verdict, score, threshold, base64 heatmap) |
| POST | `/predict_image` | Same input, returns the heatmap as a PNG (verdict and score in response headers) |

### Example request

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@bottle.png" \
  -F "category=bottle"
```

### Example response

```json
{
  "category": "bottle",
  "verdict": "DEFECTIVE",
  "anomaly_score": 3.2283,
  "threshold": 1.8646,
  "heatmap_png_base64": "iVBORw0KGgo..."
}
```

## Training Notebook

The full training pipeline (feature extraction, memory bank construction, threshold calibration and evaluation) is available in
[`notebooks/defect_detection_patchcore.ipynb`](notebooks/defect_detection_patchcore.ipynb).


## Dataset

Trained and evaluated on the **bottle** category of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), a standard benchmark for industrial anomaly detection. The dataset is not included in this repository because of its size; download it from the official page if you want to retrain.

## Adding More Product Categories

The detector loads every file matching `artifacts/patchcore_<category>.pt` at startup. To support a new product, build a memory bank for it and drop the file into `artifacts/`. It will appear automatically in `/model_info` and in the UI dropdown.

## Limitations

- Currently ships with a single trained category (`bottle`).
- Runs on CPU by default, so inference is slower than on a GPU.
- Thresholds are tuned on MVTec AD; real production lines should recalibrate them on their own data.

## License

For educational and portfolio purposes. MVTec AD is released under its own license (CC BY-NC-SA 4.0); please review it before any commercial use.