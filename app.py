from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
PUBLIC = Path(__file__).resolve().parent / "public"
app = FastAPI(title="AgriPredict V3.3 District Forecast Explorer")
@app.get("/")
def home():
    return FileResponse(PUBLIC / "index.html", headers={"Cache-Control": "no-store"})
@app.get("/api/health")
def health():
    return {"status": "ready", "version": "3.3", "mode": "precomputed district forecasts"}
app.mount("/", StaticFiles(directory=PUBLIC), name="public")
