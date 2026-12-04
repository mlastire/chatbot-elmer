from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "modelos" / "vehiculos.keras"
CLASES = ["automovil", "camioneta", "motocicleta"]
UMBRAL_CONFIANZA = 0.70

def clasificar_vehiculo(uploaded_file):
    """
    Devuelve (clase, confianza, estado).
    Si el modelo aún no existe o la confianza es baja, no inventa una clase:
    devuelve 'Por revisar' para validación administrativa.
    """
    if not MODEL_PATH.exists():
        return "Por revisar", None, "modelo_no_entrenado"

    try:
        import tensorflow as tf
        from PIL import Image
        import io

        model = tf.keras.models.load_model(MODEL_PATH)
        image = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")
        image = image.resize((224, 224))
        arr = np.asarray(image, dtype=np.float32)
        #arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        pred = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        idx = int(np.argmax(pred))
        confianza = float(pred[idx])

        if confianza < UMBRAL_CONFIANZA:
            return "Por revisar", confianza, "confianza_baja"
        return CLASES[idx], confianza, "clasificado"
    except Exception as exc:
        return "Por revisar", None, f"error_modelo: {exc}"
