# app/server.py
import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List

# ---- Configuration ----
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "iris-classifier"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Keep track of the current version in memory
current_model_version = {"version": "1"}
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{current_model_version['version']}")

# ---- Pydantic Schemas ----
class IrisSample(BaseModel):
    sepal_length: float = Field(..., ge=0)
    sepal_width:  float = Field(..., ge=0)
    petal_length: float = Field(..., ge=0)
    petal_width:  float = Field(..., ge=0)

class PredictRequest(BaseModel):
    samples: List[IrisSample]

class PredictResponse(BaseModel):
    class_id: List[int]
    class_label: List[str]

# ---- Constants ----
IRIS_LABELS = {0: "setosa", 1: "versicolor", 2: "virginica"}

# ---- FastAPI App ----
app = FastAPI(
    title="Iris Classifier API",
    description="Predict Iris species from sepal/petal measurements.",
    version="1.0.0",
)

@app.get("/health", tags=["health"])
def health():
    """Health check"""
    return {
        "status": "ok",
        "tracking_uri": MLFLOW_TRACKING_URI,
        "model_name": MODEL_NAME,
        "current_version": current_model_version["version"],
    }

@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(req: PredictRequest) -> PredictResponse:
    """Predict species for given samples"""
    global model
    df = pd.DataFrame([s.dict() for s in req.samples])
    preds = model.predict(df)
    labels = [IRIS_LABELS.get(int(p), "unknown") for p in preds]
    return PredictResponse(class_id=preds.tolist(), class_label=labels)

@app.get("/current_version", tags=["model"])
def get_current_version():
    """Return the currently served model version"""
    return {"current_version": current_model_version["version"]}

@app.post("/set_version/{version}", tags=["model"])
def set_version(version: str):
    """Change the active model version"""
    global model
    try:
        model_uri = f"models:/{MODEL_NAME}/{version}"
        model = mlflow.pyfunc.load_model(model_uri)
        current_model_version["version"] = version
        return {"message": f"Model version switched to {version}"}
    except Exception as e:
        return {"error": str(e)}
