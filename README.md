# Image Classification Web App

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Flask](https://img.shields.io/badge/Flask-3.x-black)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![Keras](https://img.shields.io/badge/Keras-2.15%20(tf.keras)-red)

An elegant, production-ready Flask web app for image classification. It loads a pre-trained model from a serialized package and exposes a simple web UI and REST API for predictions.

---

## ✨ Features
- **Fast predictions** via TensorFlow/Keras
- **Drag-and-drop UI** in the browser
- **REST API** endpoint for programmatic access
- **Robust model I/O** with compatibility shims for various Keras pickle formats
- **Configurable input size** via `model_config.json`

---

## 🧩 Tech Stack
- **Backend**: Flask
- **DL Framework**: TensorFlow 2.15 (tf.keras)
- **Serialization**: Pickle + JSON
- **Frontend**: HTML/CSS/JS (vanilla)

---

## 📁 Project Structure
```
Image-classification/
├─ complete_model.pkl          # Serialized package: {model, encoder, classes, img_size, metadata}
├─ model_config.json           # Optional config (e.g., {"img_size": 224})
├─ webapp/
│  ├─ app.py                   # Flask app (API + UI)
│  ├─ requirements.txt         # Python dependencies
│  ├─ templates/
│  │  └─ index.html            # UI
│  └─ static/
│     ├─ style.css
│     └─ app.js
└─ README.md
```

---

## 🚀 Quickstart (Windows)
1. Create/activate a virtual environment (optional if you use the provided `.venv`):
   ```powershell
   python -m venv webapp\.venv
   .\webapp\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r webapp\requirements.txt
   ```
3. Run the app:
   ```powershell
   python webapp\app.py
   ```
4. Open http://127.0.0.1:5000 in your browser.

### Quickstart (Linux/macOS)
```bash
python3 -m venv webapp/.venv
source webapp/.venv/bin/activate
pip install -r webapp/requirements.txt
python webapp/app.py
```

---

## 🔌 API
- **Endpoint**: `POST /predict`
- **Form field**: `image` (file)
- **Response**:
  ```json
  {
    "ok": true,
    "predicted_class": "cat",
    "confidence": 0.97,
    "all_probabilities": {"cat": 0.97, "dog": 0.03},
    "timestamp": "2025-01-01T12:34:56Z"
  }
  ```

### cURL example
```bash
curl -X POST \
  -F "image=@/path/to/image.jpg" \
  http://127.0.0.1:5000/predict
```

---

## 🧠 Model Artifacts
- `complete_model.pkl`: expected to contain:
  - **model**: a Keras/TensorFlow model (compatible with TF 2.15 tf.keras)
  - **encoder**: optional `LabelEncoder` (classes inferred if provided)
  - **classes**: list of class names (if absent, inferred from `encoder`)
  - **img_size**: integer (default 224)
  - **metadata**: any additional info
- `model_config.json` (optional): may override `img_size`.

The app includes a small shim to gracefully handle older pickled Keras layouts (e.g., references to `keras.src.models.sequential`) and missing private unpickle hooks.

---

## ⚙️ Configuration
- Environment variables (already set in code for convenience):
  - `KERAS_BACKEND=tensorflow`
  - `TF_USE_LEGACY_KERAS=0`
- Optional TensorFlow performance toggle:
  - Set `TF_ENABLE_ONEDNN_OPTS=0` to turn off oneDNN ops if you see numerical deltas.

---

## 🧪 Development Tips
- The Flask app runs with `debug=True` for auto-reload.
- Modify `ModelBundle.predict` if your model emits non-standard shapes.
- Update `classes` in the pickle or include a `LabelEncoder` to get human-friendly class names.

---

## 📦 Deployment
- Windows (Waitress):
  ```powershell
  pip install waitress
  waitress-serve --host=0.0.0.0 --port=5000 app:app  # run inside webapp directory
  ```
- Linux (Gunicorn):
  ```bash
  pip install gunicorn
  gunicorn -w 2 -b 0.0.0.0:5000 app:app  # run inside webapp directory
  ```
- Docker (example Dockerfile):
  ```dockerfile
  FROM python:3.11-slim
  WORKDIR /app
  COPY webapp/requirements.txt ./
  RUN pip install --no-cache-dir -r requirements.txt
  COPY . ./
  WORKDIR /app/webapp
  CMD ["python", "app.py"]
  ```

---

## 🩺 Troubleshooting
- "No module named 'keras.src.models.sequential'": Use the built-in shim (already enabled) or ensure TensorFlow 2.15.
- "type object 'Sequential' has no attribute '_unpickle_model'": Handled via a compatibility hook; ensure you use the provided app code.
- Output shape mismatches: `ModelBundle.predict` normalizes outputs to a 1D vector using the last axis as classes.

---

## 🔐 Security Notes
- This is a demo server (`debug=True`). For production:
  - Disable debug
  - Use a production WSGI server (Waitress/Gunicorn/Uvicorn)
  - Add size limits and file type validation on uploads

---

## 🤝 Contributing
- Open issues and PRs welcome. Please describe your model’s output shape and class mapping.

---

## 📜 License
Specify your license (e.g., MIT) here.