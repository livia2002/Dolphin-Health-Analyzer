# Dolphin Health Analyzer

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
