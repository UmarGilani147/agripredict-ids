from pathlib import Path
from functools import lru_cache
import json, math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT/'models/model_metadata.json').read_text())
app = FastAPI(title='AgriPredict API')

class Prediction(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    country: str
    crop: str
    year: int
    rainfall_mm: float
    pesticides_tonnes: float
    temperature: float

@lru_cache(maxsize=1)
def model():
    return joblib.load(ROOT/'models/crop_yield_model.joblib')

@app.get('/')
def home():
    return FileResponse(ROOT/'public/index.html')

@app.get('/api/health')
def health():
    try:
        model()
    except Exception as exc:
        raise HTTPException(503, 'Model could not load; check deployment logs.') from exc
    return {'status':'ready','model':META['model_name']}

@app.post('/api/predict')
def predict(row: Prediction):
    values=row.model_dump()
    if row.crop not in META['country_crop_pairs'].get(row.country, []):
        raise HTTPException(422,'Choose a country and crop combination seen during training.')
    if not 1900 <= row.year <= 2100 or row.rainfall_mm < 0 or row.pesticides_tonnes < 0 or not -90 <= row.temperature <= 60:
        raise HTTPException(422,'Input values are outside supported physical or calendar limits.')
    warnings=[]
    for key, limits in META['input_ranges'].items():
        if not limits['min'] <= values[key] <= limits['max']:
            warnings.append(f'{key} is outside the fitted historical range.')
    try:
        result=float(model().predict(pd.DataFrame([values],columns=META['features']))[0])
        if not math.isfinite(result): raise ValueError('Non-finite prediction')
    except Exception as exc:
        raise HTTPException(503,'Prediction model unavailable; check deployment logs.') from exc
    if result < 0: warnings.append('Negative estimate is not physically meaningful.')
    return {'yield_kg_ha':result,'model':META['model_name'],'warnings':warnings}

# Fallback for ASGI hosts; Vercel normally serves public assets directly.
from fastapi.staticfiles import StaticFiles
app.mount('/', StaticFiles(directory=ROOT/'public'), name='static')
