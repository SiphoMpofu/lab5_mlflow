# app/server.py
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
import pandas as pd

# ---------------------------------------------
# 🔧 Configuration
# ---------------------------------------------
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"  # MLflow tracking server URI
MODEL_NAME = "iris-classifier"                  # Registered model name
MODEL_VERSION = "1"                             # Default version to serve

# Connect to MLflow tracking server
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Load the default model version
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
model = mlflow.pyfunc.load_model(MODEL_URI)

# ---------------------------------------------
# 🧱 Data Schemas for Request and Response
# ---------------------------------------------
class IrisSample(BaseModel):
    sepal_length: float = Field(..., ge=0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0, description="Petal width in cm")

class PredictRequest(BaseModel):
    samples: List[IrisSample]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "samples": [
                        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
                        {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 4.7, "petal_width": 1.5},
                        {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}
                    ]
                }
            ]
        }
    }

# Label mapping for class IDs
IRIS_LABELS = {0: "setosa", 1: "versicolor", 2: "virginica"}

class PredictResponse(BaseModel):
    class_id: List[int]    # 0,1,2
    class_label: List[str] # setosa/versicolor/virginica

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"class_id": [0, 1, 2], "class_label": ["setosa", "versicolor", "virginica"]}
            ]
        }
    }

# ---------------------------------------------
# 🚀 FastAPI Application
# ---------------------------------------------
app = FastAPI(
    title="Iris Classifier API",
    description="Predict Iris species and manage model versions using MLflow Registry.",
    version="1.0.0",
)

# ---------------------------------------------
# ✅ API Endpoints
# ---------------------------------------------

@app.get("/health", tags=["health"])
def health():
    """Check API and model registry connection."""
    return {
        "status": "ok",
        "model_uri": MODEL_URI,
        "serving_version": MODEL_VERSION
    }

@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["prediction"],
    summary="Predict Iris species",
    description="Send one or more Iris samples; returns class IDs and species names."
)
def predict(req: PredictRequest) -> PredictResponse:
    """Run predictions using the currently loaded model version."""
    df = pd.DataFrame([s.dict() for s in req.samples])
    preds = model.predict(df)
    labels = [IRIS_LABELS[i] for i in preds]
    return PredictResponse(class_id=preds.tolist(), class_label=labels)

@app.get("/current_version", tags=["model"])
def get_current_version():
    """Get the currently served model version."""
    return {
        "model_name": MODEL_NAME,
        "current_serving_version": MODEL_VERSION
    }

@app.post("/set_version/{version}", tags=["model"])
def set_version(version: str):
    """Switch the served model version dynamically."""
    global model, MODEL_VERSION, MODEL_URI
    try:
        new_uri = f"models:/{MODEL_NAME}/{version}"
        model = mlflow.pyfunc.load_model(new_uri)
        MODEL_VERSION = version
        MODEL_URI = new_uri
        return {
            "message": f"✅ Now serving {MODEL_NAME} version {version}",
            "model_uri": new_uri
        }
    except Exception as e:
        return {"error": str(e)}
