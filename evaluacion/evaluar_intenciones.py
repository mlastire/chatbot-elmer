
from pathlib import Path
from time import perf_counter

import pandas as pd


from chatbot.motor_chatbot import detectar_intencion
from evaluacion.metricas import calcular_metricas

from chatbot.motor_chatbot import (
    detectar_intencion,
    detectar_intencion_reglas
)

from chatbot.clasificador_intenciones import (
    clasificar_intencion
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datos" / "evaluacion" / "intenciones.csv"


def evaluar_intenciones(modo="reglas"):
    df = pd.read_csv(DATASET, encoding="cp1252") # Esta codificación la modifique porque me marcaba error: 'utf-8' codec can't decode byte 0xf

    registros = []

    for _, fila in df.iterrows():

        inicio = perf_counter()

        intencion, puntaje = clasificar_intencion(
            str(fila["mensaje"])
        )

        tiempo = perf_counter() - inicio

        registros.append({
            "mensaje": fila["mensaje"],
            "real": fila["intencion"],
            "prediccion": intencion,
            "puntaje": puntaje,
            "tiempo": tiempo,
            "correcto": fila["intencion"] == intencion
        })

    detalle = pd.DataFrame(registros)

    resultado = calcular_metricas(
        detalle["real"],
        detalle["prediccion"]
    )

    resultado["detalle"] = detalle

    resultado["tiempo_promedio"] = (
        detalle["tiempo"].mean()
    )

    return resultado
