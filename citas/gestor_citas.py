from pathlib import Path
from datetime import datetime
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "database" / "caty.db"
IMAGE_DIR = ROOT / "evidencias" / "vehiculos"

COLUMNAS = [
    "folio", "fecha_registro", "nombre_cliente", "telefono",
    "fraccionamiento", "fecha_cita", "hora_cita", "imagen_vehiculo",
    "tipo_vehiculo", "confianza_modelo", "vendedor", "estatus", "acceso"
]

def conectar():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn

def inicializar_db():
    with conectar() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS citas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folio TEXT NOT NULL UNIQUE,
                fecha_registro TEXT NOT NULL,
                nombre_cliente TEXT NOT NULL,
                telefono TEXT NOT NULL,
                fraccionamiento TEXT NOT NULL,
                fecha_cita TEXT NOT NULL,
                hora_cita TEXT NOT NULL,
                imagen_vehiculo TEXT NOT NULL,
                tipo_vehiculo TEXT NOT NULL,
                confianza_modelo REAL,
                vendedor TEXT,
                estatus TEXT NOT NULL DEFAULT 'Pendiente',
                acceso TEXT NOT NULL DEFAULT 'Pendiente'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_citas_fecha ON citas(fecha_cita)")
        conn.commit()

def siguiente_folio(fecha_cita: str) -> str:
    fecha = fecha_cita.replace("-", "")
    prefijo = f"VIS-{fecha}-"
    with conectar() as conn:
        fila = conn.execute(
            "SELECT folio FROM citas WHERE folio LIKE ? ORDER BY folio DESC LIMIT 1",
            (prefijo + "%",)
        ).fetchone()
    consecutivo = int(fila["folio"].split("-")[-1]) + 1 if fila else 1
    return f"{prefijo}{consecutivo:04d}"

def guardar_imagen(uploaded_file, folio: str) -> str:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Formato no permitido. Utiliza JPG, PNG o WEBP.")
    destino = IMAGE_DIR / f"{folio}{extension}"
    destino.write_bytes(uploaded_file.getvalue())
    return str(destino.relative_to(ROOT))

def registrar_cita(datos: dict) -> str:
    # Folio y alta dentro de una transacción para evitar consecutivos duplicados.
    fecha = datos["fecha_cita"].strftime("%Y-%m-%d")
    prefijo = f"VIS-{fecha.replace('-', '')}-"
    with conectar() as conn:
        conn.execute("BEGIN IMMEDIATE")
        fila = conn.execute(
            "SELECT folio FROM citas WHERE folio LIKE ? ORDER BY folio DESC LIMIT 1",
            (prefijo + "%",)
        ).fetchone()
        consecutivo = int(fila["folio"].split("-")[-1]) + 1 if fila else 1
        folio = f"{prefijo}{consecutivo:04d}"
        ruta = guardar_imagen(datos["imagen"], folio)
        conn.execute("""
            INSERT INTO citas (
                folio, fecha_registro, nombre_cliente, telefono, fraccionamiento,
                fecha_cita, hora_cita, imagen_vehiculo, tipo_vehiculo,
                confianza_modelo, vendedor, estatus, acceso
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'Pendiente', 'Pendiente')
        """, (
            folio, datetime.now().isoformat(timespec="seconds"),
            datos["nombre_cliente"].strip(), datos["telefono"].strip(),
            datos["fraccionamiento"], fecha, datos["hora_cita"].strftime("%H:%M"),
            ruta, datos["tipo_vehiculo"], datos.get("confianza_modelo")
        ))
        conn.commit()
    return folio

def listar_citas(fecha_desde=None, fecha_hasta=None):
    sql = "SELECT * FROM citas"
    params = []
    filtros = []
    if fecha_desde:
        filtros.append("fecha_cita >= ?")
        params.append(str(fecha_desde))
    if fecha_hasta:
        filtros.append("fecha_cita <= ?")
        params.append(str(fecha_hasta))
    if filtros:
        sql += " WHERE " + " AND ".join(filtros)
    sql += " ORDER BY fecha_cita, hora_cita"
    with conectar() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]

def actualizar_cita(folio, vendedor, estatus, acceso, tipo_vehiculo=None):
    with conectar() as conn:
        conn.execute("""
            UPDATE citas
            SET vendedor=?, estatus=?, acceso=?, tipo_vehiculo=COALESCE(?, tipo_vehiculo)
            WHERE folio=?
        """, (vendedor or None, estatus, acceso, tipo_vehiculo, folio))
        conn.commit()
