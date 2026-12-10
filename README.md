# Dolphin Health Analyzer

The FastAPI backend in `backend/` (Pydantic schemas in `backend/schemas.py`) serves `/api/*` and, when a production build is present, the SPA from `frontend/dist`.
The React + TypeScript frontend in `frontend/` (Vite) uploads spirometry workbooks and renders diagnostics.
The scientific core in `core/` segments breaths, computes Fahlman features, and runs the captive and beached classifiers.
Trained weights live in `assets/` and are loaded by `core/models/inference.py`.
`tests/` is the pytest suite run in CI.

`assets/dolphin_rf_model_breath.pkl` (captive) and `assets/dolphin_beached_model_breath.pkl` (beached) are serialized scikit-learn classifiers plus thresholds, feature medians, and training metadata used at inference; they are not raw recordings.

Run the following commands to start the web application:

```bash
py -m pip install -r requirements.txt fastapi "uvicorn[standard]" python-multipart
py -m uvicorn backend.main:app --port 8000
```

Then you can access the app through `http://localhost:8000`.

> **Windows Note (Smart App Control):** If Windows blocks `.exe` or `.pyd` files inside a virtual environment (`.venv`), do not create a `.venv`—run the commands above directly with `py -m` using your global Python installation.

---

### Rebuild Frontend (only if `frontend/dist/` is missing or after UI edits)

```bash
cd frontend
npm install
npm run build
```
