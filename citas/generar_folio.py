# La generación definitiva del folio se realiza dentro de registrar_cita()
# usando BEGIN IMMEDIATE en SQLite para evitar duplicados cuando hay
# varios usuarios registrando citas simultáneamente.
from .gestor_citas import siguiente_folio
