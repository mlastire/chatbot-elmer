from pathlib import Path
import pandas as pd
from .gestor_citas import listar_citas, ROOT

EXPORT_PATH = ROOT / "datos" / "bitacora_citas.xlsx"

def exportar_bitacora():
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    registros = listar_citas()
    df = pd.DataFrame(registros)
    columnas = [
        "folio", "fecha_registro", "nombre_cliente", "telefono",
        "fraccionamiento", "fecha_cita", "hora_cita", "imagen_vehiculo",
        "tipo_vehiculo", "confianza_modelo", "vendedor", "estatus", "acceso"
    ]
    if df.empty:
        df = pd.DataFrame(columns=columnas)
    else:
        df = df.reindex(columns=columnas)
    with pd.ExcelWriter(EXPORT_PATH, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Citas", index=False)
        ws = writer.sheets["Citas"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            letra = col[0].column_letter
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[letra].width = min(max(max_len + 2, 12), 42)
    return EXPORT_PATH
