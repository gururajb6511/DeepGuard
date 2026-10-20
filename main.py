from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import tempfile
import pandas as pd

from predict import predict_image

app = FastAPI(
    title="DeepGuard API",
    description="API for DeepGuard deepfake & AI-generated image detection",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "DeepGuard",
        "version": "2.0.0",
        "model": "MobileNetV2 Transfer Learning",
        "threshold": 0.60
    }

@app.get("/audit-summary")
def audit_summary():
    review_csv = Path(__file__).resolve().parent / "data" / "audit" / "category_review.csv"
    if not review_csv.is_file():
        return {"status": "not_available", "message": "Audit not yet completed."}

    df = pd.read_csv(review_csv)
    total = len(df)
    reviewed = int(df["reviewed"].sum())
    categories = df["category"].value_counts().to_dict()
    concerns = df["label_concern"].value_counts().to_dict()

    return {
        "status": "completed",
        "total_sample_images": total,
        "reviewed_images": reviewed,
        "categories_distribution": categories,
        "label_concerns": concerns,
        "estimated_clean_label_rate": f"{round((total - concerns.get('possible_mislabel', 0)) / total * 100, 2)}%"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_path = None
    try:
        suffix = Path(file.filename or "").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        result = predict_image(temp_path, include_gradcam=True)

        return {
            "filename": file.filename,
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {str(error)}"
        ) from error
    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()
