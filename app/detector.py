import base64
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class Detector:
    def __init__(self):
        # frozen ResNet18, used only to extract features
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        # load every artifact file: one per category
        self.categories = {}
        for path in sorted(ARTIFACTS_DIR.glob("patchcore_*.pt")):
            art = torch.load(path, map_location="cpu", weights_only=True)
            art["bank"] = art["bank"].float()      # saved as float16, compute in float32
            self.categories[art["category"]] = art

    @torch.no_grad()
    def _features(self, x):
        x = (x - self.mean) / self.std
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer1(x)
        f2 = b.layer2(x)
        f3 = b.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)

    @torch.no_grad()
    def _anomaly_map(self, x, bank, size):
        f = self._features(x)
        _, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(h * w, c)
        dists = [torch.cdist(chunk, bank).min(dim=1).values for chunk in f.split(1024)]
        m = torch.cat(dists).view(1, 1, h, w)
        m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)
        return TF.gaussian_blur(m, kernel_size=[33, 33], sigma=[4.0, 4.0])

    @staticmethod
    def _overlay(img, amap, threshold):
        # show red only where the error is above the threshold
        heat = ((amap[0, 0] - threshold) / threshold).clamp(0, 1)
        alpha = 0.7 * heat
        red = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
        out = img[0] * (1 - alpha) + red * alpha
        arr = (out.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @torch.no_grad()
    def predict(self, image: Image.Image, category: str):
        art = self.categories[category]
        size = art["img_size"]
        x = T.Compose([T.Resize((size, size)), T.ToTensor()])(image.convert("RGB")).unsqueeze(0)

        amap = self._anomaly_map(x, art["bank"], size)
        score = float(amap.max())
        threshold = float(art["threshold"])

        return {
            "category": category,
            "verdict": "DEFECTIVE" if score > threshold else "GOOD",
            "anomaly_score": round(score, 4),
            "threshold": round(threshold, 4),
            "heatmap_png_base64": self._overlay(x, amap, threshold),
        }