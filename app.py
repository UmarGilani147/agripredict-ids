from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
PUBLIC = Path(__file__).resolve().parent / "public"
app = FastAPI(title="AgriPredict District Forecast Explorer")
@app.get("/")
def home():
    return FileResponse(PUBLIC / "index.html")
@app.get("/api/health")
def health():
    return {"status": "ready", "mode": "precomputed district forecasts"}
app.mount("/", StaticFiles(directory=PUBLIC), name="public")
