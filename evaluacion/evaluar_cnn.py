
from pathlib import Path
from io import BytesIO
from time import perf_counter

import pandas as pd

from vision.clasificador_vehiculos import clasificar_vehiculo
from evaluacion.metricas import calcular_metricas


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datos" / "evaluacion" / "vehiculos"


def evaluar_cnn():

    registros = []

    categorias = [
        "automovil",
        "camioneta",
        "motocicleta"
    ]

    for categoria in categorias:

        carpeta = DATASET / categoria

        if not carpeta.exists():
            raise FileNotFoundError(
                f"No existe: {carpeta}"
            )

        for ruta in sorted(carpeta.iterdir()):

            if ruta.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp"
            }:
                continue

            imagen = BytesIO(ruta.read_bytes())

            inicio = perf_counter()

            tipo, confianza, estado = clasificar_vehiculo(
                imagen
            )

            tiempo = perf_counter() - inicio

            registros.append({
                "imagen": ruta.name,
                "real": categoria,
                "prediccion": tipo,
                "confianza": confianza,
                "estado": estado,
                "tiempo": tiempo,
                "correcto": categoria == tipo
            })

    df = pd.DataFrame(registros)

    if df.empty:
        raise ValueError("No hay imágenes de evaluación.")

    resultado = calcular_metricas(
        df["real"],
        df["prediccion"]
    )

    resultado["detalle"] = df
    resultado["tiempo_promedio"] = df["tiempo"].mean()

    return resultado
