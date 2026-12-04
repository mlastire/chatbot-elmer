
from pathlib import Path
from io import BytesIO

from vision.clasificador_vehiculos import clasificar_vehiculo

BASE = Path("dataset_vehiculos")

categorias = [
    "automovil",
    "camioneta",
    "motocicleta"
]

for categoria in categorias:

    carpeta = BASE / categoria

    imagenes = [
        p for p in carpeta.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]

    if not imagenes:
        print(f"No hay imágenes en {carpeta}")
        continue

    imagen = imagenes[0]

    # Leer la fotografía en memoria
    contenido = imagen.read_bytes()
    archivo_imagen = BytesIO(contenido)

    # Clasificar con la red neuronal
    tipo, confianza, estado = clasificar_vehiculo(
        archivo_imagen
    )

    print("\n-----------------------------")
    print("Categoría real:", categoria)
    print("Imagen:", imagen.name)
    print("Predicción:", tipo)

    if confianza is not None:
        print(f"Confianza: {confianza:.2%}")
    else:
        print("Confianza: No disponible")

    print("Estado:", estado)
