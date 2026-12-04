
from pathlib import Path

import pandas as pd

from chatbot.motor_chatbot import intenciones


ROOT = Path(__file__).resolve().parent

DESTINO = ROOT / "datos" / "entrenamiento" / "intenciones.csv"

registros = []

for intencion, datos in intenciones.items():

    for ejemplo in datos["ejemplos"]:

        registros.append({
            "mensaje": ejemplo,
            "intencion": intencion
        })


# Consultas fuera del dominio inmobiliario

desconocidas = [
    "Cuál es el clima de mañana",
    "Quiero comprar un teléfono",
    "Quién ganó el partido",
    "Cómo preparo una pizza",
    "Necesito un boleto de avión",
    "Recomiéndame una película",
    "Cómo reparo mi computadora",
    "Cuál es la capital de Francia",
    "Quiero escuchar música",
    "Dónde puedo comprar zapatos"
]

for mensaje in desconocidas:

    registros.append({
        "mensaje": mensaje,
        "intencion": "desconocida"
    })


df = pd.DataFrame(registros)

df = df.drop_duplicates()

DESTINO.parent.mkdir(
    parents=True,
    exist_ok=True
)

if DESTINO.exists():

    raise FileExistsError(
        f"El dataset ya existe: {DESTINO}"
    )

df.to_csv(
    DESTINO,
    index=False,
    encoding="utf-8-sig"
)

print("Dataset generado:", DESTINO)

print("\nDistribución de intenciones:")

print(df["intencion"].value_counts())

print("\nTotal de mensajes:", len(df))