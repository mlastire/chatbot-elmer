import csv
import shutil
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent

archivo = ROOT / "datos" / "intenciones.csv"
respaldo = ROOT / "datos" / "intenciones_respaldo.csv"

# Leer archivo original
try:
    contenido = archivo.read_text(encoding="utf-8-sig")
except UnicodeDecodeError:
    contenido = archivo.read_text(encoding="cp1252")

registros = []

# Corregir estructura de las filas
for numero, fila in enumerate(
    csv.reader(contenido.splitlines()), start=1
):

    if not fila:
        continue

    if len(fila) == 1:
        fila = fila[0].rsplit(",", 1)

    if len(fila) != 2:
        raise ValueError(
            f"Formato incorrecto en línea {numero}: {fila}"
        )

    registros.append([
        fila[0].strip(),
        fila[1].strip()
    ])

# Validar encabezado
if not registros or registros[0] != ["mensaje", "intencion"]:
    raise ValueError("El encabezado del CSV no es válido.")

# Crear DataFrame
df = pd.DataFrame(
    registros[1:],
    columns=["mensaje", "intencion"]
)

# Crear respaldo del archivo original
if not respaldo.exists():
    shutil.copy2(archivo, respaldo)

# Guardar archivo corregido
df.to_csv(
    archivo,
    index=False,
    encoding="utf-8-sig",
    sep=","
)

print("\nArchivo corregido correctamente.")
print("Respaldo:", respaldo)
print("Registros:", len(df))

print("\nColumnas encontradas:")
print(df.columns.tolist())

print("\nPrimeros registros:")
print(df.head())

print("\nDistribución de intenciones:")
print(df["intencion"].value_counts())