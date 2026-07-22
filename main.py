from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import os
from model import IrisClassification

app = FastAPI(title="Iris Classifier API", version="1.0.0")

# ──────────────────────────────────────────────
# Model yükleme
# ──────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "iris_model.pth")

CLASS_NAMES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
CLASS_COLORS = ["#4ade80", "#60a5fa", "#f472b6"]

model = IrisClassification()

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    print("✅ Model başarıyla yüklendi.")
else:
    print(f"⚠️  Model dosyası bulunamadı: {MODEL_PATH}")
    print("   Lütfen 'iris_model.pth' dosyasını proje klasörüne koyun.")


# ──────────────────────────────────────────────
# Şemalar
# ──────────────────────────────────────────────
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., ge=4.0, le=8.0, description="Çanak yaprak uzunluğu (cm)")
    sepal_width:  float = Field(..., ge=1.5, le=5.0, description="Çanak yaprak genişliği (cm)")
    petal_length: float = Field(..., ge=0.5, le=7.5, description="Taç yaprak uzunluğu (cm)")
    petal_width:  float = Field(..., ge=0.0, le=3.0, description="Taç yaprak genişliği (cm)")


class PredictionResponse(BaseModel):
    predicted_class: str
    class_index: int
    confidence: float
    probabilities: dict[str, float]


# ──────────────────────────────────────────────
# Endpoint: Tahmin
# ──────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(features: IrisFeatures):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=503,
            detail="Model dosyası henüz yüklenmedi. Lütfen 'iris_model.pth' dosyasını ekleyin."
        )

    input_tensor = torch.tensor(
        [[features.sepal_length, features.sepal_width,
          features.petal_length, features.petal_width]],
        dtype=torch.float32
    )

    with torch.inference_mode():
        logits = model(input_tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().tolist()

    class_index = int(torch.argmax(torch.tensor(probs)).item())

    return PredictionResponse(
        predicted_class=CLASS_NAMES[class_index],
        class_index=class_index,
        confidence=round(probs[class_index] * 100, 2),
        probabilities={
            CLASS_NAMES[i]: round(probs[i] * 100, 2)
            for i in range(3)
        }
    )


# ──────────────────────────────────────────────
# Statik dosyalar & Ana sayfa
# ──────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": os.path.exists(MODEL_PATH)
    }
