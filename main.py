
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import tempfile

from predict import predict_image


app = FastAPI(
    title="DeepGuard API",
    description="API for DeepGuard deepfake detection",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "DeepGuard"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = None

    try:
        # Save the uploaded image temporarily
        suffix = Path(file.filename or "").suffix or ".img"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        # Use the existing DeepGuard prediction function
        result = predict_image(temp_path)

        return {
            "filename": file.filename,
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    finally:
        # Remove the temporary file after processing
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()