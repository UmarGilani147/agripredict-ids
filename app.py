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
PK_META = json.loads((ROOT/'models/crop_model_metadata.json').read_text())
PK_DATA = pd.read_csv(ROOT/'public/updated_ml_dataset.csv')
PK_RECENT = json.loads((ROOT/'public/recent_year_scenarios.json').read_text())

@lru_cache(maxsize=1)
def pakistan_model():
    return joblib.load(ROOT/'models/crop_specific_models.joblib')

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
        pakistan_model()
    except Exception as exc:
        raise HTTPException(503, 'Model could not load; check deployment logs.') from exc
    return {'status':'ready','model':META['model_name']}

@app.post('/api/predict')
def predict(row: Prediction):
    values=row.model_dump()
    if row.country == 'Pakistan' and row.crop in PK_META['supported_crops']:
        if not 1990 <= row.year <= 2026 or row.rainfall_mm < 0 or row.pesticides_tonnes < 0 or not -90 <= row.temperature <= 60:
            raise HTTPException(422, 'Invalid inputs for Pakistan model.')
        warnings = ['Pakistan model fitted on 1990–2024; climate inputs represent five agricultural locations.']
        for key in ['rainfall_mm','temperature','pesticides_tonnes']:
            if not PK_DATA[key].min() <= values[key] <= PK_DATA[key].max():
                warnings.append(f'{key} is outside the fitted input range.')
        if row.year > 2024:
            warnings.append('Scenario estimate outside training years; not observed yield.')
            rec = next((r for r in PK_RECENT if r['year']==row.year and r['crop']==row.crop), None)
            if rec:
                warnings.append('Reference inputs: '+rec['climate_status']+'; pesticide '+rec['pesticide_status']+'. Inputs can be edited.')
                if rec['provisional_observed_yield_kg_ha'] is not None:
                    warnings.append(f"Separate provisional 2025–26 observation: {rec['provisional_observed_yield_kg_ha']:,.2f} kg/ha.")
        details = PK_META['crop_models'][row.crop]
        if not details['features']:
            warnings.append('Constant reference estimate from the latest observed yield; not a year-specific historical reconstruction.')
        elif details['features'] == ['year']:
            warnings.append('Trend model uses year only; climate and pesticide inputs do not affect this estimate.')
        if row.crop in ['Sorghum','Sweet potatoes']:
            warnings.append('Low reliability in recent-year evaluation; interpret cautiously.')
        if row.year <= 2024:
            obs = PK_DATA[(PK_DATA.crop == row.crop) & (PK_DATA.year == row.year)]
            if len(obs) == 1:
                warnings.append(f"Separate historical observed yield: {obs.iloc[0].yield_kg_ha:,.2f} kg/ha.")
        try:
            fitted = pakistan_model()[row.crop]
            result = float(fitted['constant_prediction'] if fitted['model'] is None else fitted['model'].predict(pd.DataFrame([values],columns=fitted['features']))[0])
            if not math.isfinite(result): raise ValueError('Non-finite prediction')
        except Exception as exc:
            raise HTTPException(503,'Pakistan model unavailable; check deployment logs.') from exc
        return {'yield_kg_ha':max(0,result),'model':details['model_name']+' (Pakistan V2.5)','warnings':warnings}
    if not 1990 <= row.year <= 2013:
        raise HTTPException(422,'Original global model supports 1990–2013 only.')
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
