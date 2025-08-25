import os
# Ensure Keras uses TensorFlow backend when loading models pickled with 'keras'
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "0")  # prefer Keras 3 if installed

import io
import json
import pickle
from datetime import datetime

from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np

# TensorFlow is required by the saved model
import tensorflow as tf

# Some PKL objects reference sklearn's LabelEncoder
try:
    from sklearn.preprocessing import LabelEncoder  # noqa: F401
except Exception:
    # If sklearn isn't present, the app will error on load; we'll surface a clear message instead
    pass

# Compatibility shim for pickles importing 'keras.src.models.sequential'
# Always ensure that import path exists, mapping to tf.keras.models
try:
    import importlib, sys as _sys, types as _types
    try:
        importlib.import_module("keras.src.models.sequential")
    except Exception:
        from tensorflow import keras as _tfk
        # Ensure base aliases
        _sys.modules.setdefault("keras", _tfk)
        # Create dummy keras.src and keras.src.models modules if missing
        _sys.modules.setdefault("keras.src", _types.ModuleType("keras.src"))
        _sys.modules.setdefault("keras.src.models", _types.ModuleType("keras.src.models"))
        # Point keras.src.models.sequential to tf.keras.models
        _sys.modules["keras.src.models.sequential"] = _tfk.models
except Exception:
    pass

# Provide missing private unpickle hook expected by older Keras pickles
try:
    from tensorflow import keras as _tfk
    import numpy as _np

    def _compat_unpickle_model(*args, **kwargs):
        # Try to extract a config dict and optional weights list from varied arg shapes
        config = None
        weights = None
        # Pull from kwargs if present
        if "config" in kwargs:
            config = kwargs.get("config")
        if "weights" in kwargs:
            weights = kwargs.get("weights")
        # Inspect positional args
        for a in args:
            if config is None and isinstance(a, dict):
                # Heuristic: config is a dict; may be nested under 'config'
                config = a.get("config", a)
            elif weights is None and isinstance(a, (list, tuple)):
                # Heuristic: weights look like list/tuple of arrays
                if len(a) and (isinstance(a[0], (_np.ndarray, list, tuple)) or hasattr(a[0], "shape")):
                    weights = a
        # Build model from config when available; otherwise return minimal model
        if config is None:
            model = _tfk.Sequential()
        else:
            try:
                model = _tfk.models.model_from_config(config)
            except Exception:
                # Fallback to Sequential-specific from_config
                try:
                    model = _tfk.Sequential.from_config(config.get("config", config))
                except Exception as _e:
                    # As last resort, return empty Sequential to avoid hard crash
                    model = _tfk.Sequential()
        # Load weights if provided
        if weights is not None:
            try:
                model.set_weights(weights)
            except Exception:
                pass
        return model

    # Attach hook on common classes looked up by pickle
    try:
        _tfk.models.Sequential._unpickle_model = staticmethod(_compat_unpickle_model)  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        _tfk.models.Model._unpickle_model = staticmethod(_compat_unpickle_model)  # type: ignore[attr-defined]
    except Exception:
        pass
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "webapp" else BASE_DIR

# Default paths for saved artifacts at project root
DEFAULT_PKL_PATH = os.path.join(ROOT_DIR, "complete_model.pkl")
DEFAULT_CONFIG_PATH = os.path.join(ROOT_DIR, "model_config.json")

app = Flask(__name__, static_folder="static", template_folder="templates")


class ModelBundle:
    """Wraps loaded artifacts and provides prediction util."""

    def __init__(self, pkl_path: str = DEFAULT_PKL_PATH, config_path: str = DEFAULT_CONFIG_PATH):
        self.pkl_path = pkl_path
        self.config_path = config_path
        self.model = None
        self.encoder = None
        self.img_size = 224
        self.classes = []
        self.metadata = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.pkl_path):
            raise FileNotFoundError(f"PKL model not found at: {self.pkl_path}")

        with open(self.pkl_path, "rb") as f:
            package = pickle.load(f)

        # Unpack expected fields
        self.model = package.get("model")
        self.encoder = package.get("encoder")
        self.img_size = int(package.get("img_size", 224))
        self.classes = package.get("classes") or (
            list(self.encoder.classes_) if self.encoder is not None else []
        )
        self.metadata = package.get("metadata", {})

        # Fallback to JSON config if available
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as cf:
                    cfg = json.load(cf)
                self.img_size = int(cfg.get("img_size", self.img_size))
            except Exception:
                pass

        if not self.model:
            raise RuntimeError("Model missing inside PKL package")
        if not self.classes:
            raise RuntimeError("Classes missing inside PKL package")

    def preprocess(self, pil_image: Image.Image) -> np.ndarray:
        # Ensure RGB and resize to expected size, then normalize [0,1]
        img = pil_image.convert("RGB").resize((self.img_size, self.img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)
        return arr

    def predict(self, img_batch: np.ndarray) -> dict:
        # Run model prediction and normalize to a 1D vector of class scores
        preds = self.model.predict(img_batch)
        # If model returns list/tuple (e.g., [array, ...]), pick the first array-like
        if isinstance(preds, (list, tuple)):
            for item in preds:
                if hasattr(item, "shape"):
                    preds = item
                    break
        arr = np.asarray(preds)
        # Normalize dimensionality: collapse to (classes,) using last axis as class dimension
        if arr.ndim == 0:
            arr = np.array([float(arr)], dtype=np.float32)
        elif arr.ndim == 1:
            arr = arr.astype(np.float32)
        else:
            # Reshape to (N, C) where C is last axis (class dimension), then take first row
            arr = arr.reshape(-1, arr.shape[-1])[0].astype(np.float32)
        # Convert logits to probabilities via softmax (numerically stable)
        try:
            exps = np.exp(arr - np.max(arr))
            denom = np.sum(exps)
            probs_arr = exps / (denom if denom > 0 else 1.0)
        except Exception:
            s = np.sum(arr)
            probs_arr = arr / (s if s != 0 else 1.0)
        # Top prediction
        max_idx = int(np.argmax(probs_arr))
        top_class = self.classes[max_idx] if self.classes and max_idx < len(self.classes) else str(max_idx)
        top_conf = float(probs_arr[max_idx])
        # Build full probability mapping
        names = self.classes if self.classes and len(self.classes) == probs_arr.shape[0] else [str(i) for i in range(probs_arr.shape[0])]
        all_probs = {str(names[i]): float(probs_arr[i]) for i in range(probs_arr.shape[0])}
        return {
            "predicted_class": top_class,
            "confidence": top_conf,
            "all_probabilities": all_probs,
        }


# Load model bundle at startup
try:
    bundle = ModelBundle()
    LOAD_ERROR = None
except Exception as e:
    bundle = None
    LOAD_ERROR = str(e)


@app.route("/")
def index():
    # If model failed to load, surface a helpful message on the UI
    return render_template(
        "index.html",
        load_error=LOAD_ERROR,
        classes=(bundle.classes if bundle else []),
        metadata=(bundle.metadata if bundle else {}),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if LOAD_ERROR:
        return jsonify({"ok": False, "error": f"Model failed to load: {LOAD_ERROR}"}), 500

    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No file part 'image' in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"ok": False, "error": "No file selected"}), 400

    try:
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes))

        arr = bundle.preprocess(pil_image)
        result = bundle.predict(arr)

        return jsonify({
            "ok": True,
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "all_probabilities": result["all_probabilities"],
            "timestamp": datetime.utcnow().isoformat() + "Z",
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    # Run the app on localhost:5000
    app.run(host="0.0.0.0", port=5000, debug=True)