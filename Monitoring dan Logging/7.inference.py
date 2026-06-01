import time
import psutil
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import mlflow.pyfunc
from prometheus_client import make_asgi_app
from prometheus_exporter import *

app = FastAPI(title="House Pricing ML API")

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

try:
    print("Memuat model MLflow...")
    model = mlflow.pyfunc.load_model("model_artifact")
    print("Model berhasil dimuat!")
except Exception as e:
    print(f"Gagal memuat model: {e}")

class HouseData(BaseModel):
    bedrooms: float
    bathrooms: float
    building_size_m2: float
    land_size_m2: float
    city_encoded: int
    district_encoded: int
    certificate_encoded: int
    furnishing_encoded: int

class PredictRequest(BaseModel):
    instances: List[HouseData]

@app.post("/predict")
def predict(request: PredictRequest):
    REQUEST_COUNT.labels(endpoint="/predict").inc()
    start_time = time.time()
    
    try:
        CPU_USAGE.set(psutil.cpu_percent())
        RAM_USAGE.set(psutil.virtual_memory().used)
        
        data_dicts = [item.dict() for item in request.instances]
        df = pd.DataFrame(data_dicts)
        
        BATCH_SIZE.observe(len(df))
        for b in df['bedrooms']: INPUT_BEDROOMS.observe(b)
        for s in df['building_size_m2']: INPUT_BUILDING_SIZE.observe(s)
        
        predictions = model.predict(df)
        for p in predictions: PREDICTION_VALUE.observe(p)
        
        SUCCESS_COUNT.inc()
        LATENCY.observe(time.time() - start_time)
        
        return {"status": "success", "predictions": predictions.tolist()}
    
    except Exception as e:
        ERROR_COUNT.labels(error_type=type(e).__name__).inc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)