
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from evaluacion.metricas import calcular_metricas


ROOT = Path(__file__).resolve().parents[1]

MODELO = ROOT / "modelos" / "modelo_sentimientos.pkl"

DATASET = (
    ROOT / "datos" / "evaluacion" / "datos_sentimientos.csv"
)


def evaluar_svm():

    modelo = joblib.load(MODELO)

    df = pd.read_csv(DATASET, encoding="cp1252") # Esta codificación la modifique porque me marcaba error: 'utf-8' codec can't decode byte 0xf3 

    mensajes = df["mensaje"].astype(str)

    inicio = perf_counter()

    predicciones = modelo.predict(mensajes)

    tiempo = perf_counter() - inicio

    df["real"] = df["sentimiento"]
    df["prediccion"] = predicciones

    df["correcto"] = (
        df["real"] == df["prediccion"]
    )

    resultado = calcular_metricas(
        df["real"],
        df["prediccion"]
    )

    resultado["detalle"] = df

    resultado["tiempo_promedio"] = tiempo / len(df)

    return resultado
