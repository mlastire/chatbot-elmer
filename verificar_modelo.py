

import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ruta = ROOT / "modelos" / "modelo_intenciones.pkl"

contenido = joblib.load(ruta)

print("\n===== VERIFICACIÓN DEL ARCHIVO =====")

print("Tipo:", type(contenido).__name__)

if isinstance(contenido, dict):

    print("\n===== CLAVES DEL DICCIONARIO =====")

    for clave, valor in contenido.items():

        print(f"\nClave: {clave}")
        print(f"Tipo: {type(valor).__name__}")
        print("Predict:", hasattr(valor, "predict"))
        print("Predict proba:", hasattr(valor, "predict_proba"))

        if hasattr(valor, "classes_"):
            print("Clases:", valor.classes_)

        if isinstance(valor, (str, int, float, bool)):
            print("Valor:", valor)

else:

    print("Predict:", hasattr(contenido, "predict"))

    print(
        "Predict proba:",
        hasattr(contenido, "predict_proba")
    )