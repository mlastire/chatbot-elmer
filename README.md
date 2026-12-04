# ELMER_INMOBILIARIO

Aplicación inicial de Caty con Streamlit, chatbot por reglas, registro de citas,
clasificación de vehículos mediante TensorFlow/Keras y bitácora exportable a XLSX.

## 1. Preparar entorno (Windows PowerShell)

Se recomienda Python 3.10 o 3.11 para facilitar la instalación de TensorFlow.

```powershell
cd CATY_INMOBILIARIO
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Ejecutar

```powershell
streamlit run app.py
```

## 3. Habilitar administración

Define una contraseña antes de iniciar Streamlit:

```powershell
$env:CATY_ADMIN_PASSWORD="cambia-esta-clave"
streamlit run app.py
```

El panel administrativo no se habilita si la variable no está configurada.

## 4. Entrenar el clasificador

Crea las carpetas:

```text
dataset_vehiculos/
    automovil/
    camioneta/
    motocicleta/
```

Agrega fotografías etiquetadas correctamente. Separa variedad de modelos,
ángulos, iluminación, fondos y condiciones. Como punto de partida práctico,
reúne cientos de imágenes por clase; más datos diversos y bien etiquetados
mejoran la generalización.

Ejecuta:

```powershell
python -m vision.entrenar_modelo
```

El modelo se guardará en `modelos/vehiculos.keras`.

**Importante:** hasta entrenar y validar el modelo, las imágenes se registran
como `Por revisar`. No se simula una predicción neuronal. El administrador
puede corregir la clasificación manualmente.

## 5. Datos y privacidad

- SQLite (`database/caty.db`) es la fuente principal.
- Las imágenes se guardan en `evidencias/vehiculos/`.
- El XLSX se genera desde SQLite al exportarlo.
- Restringe el acceso a la carpeta de evidencias y establece un periodo de
  conservación de imágenes.
- Para uso real en internet, añade autenticación robusta, HTTPS, límites de
  carga, copias de seguridad y política de privacidad.

## 6. Notas de integración

El módulo `chatbot/motor_chatbot.py` conserva y adapta la lógica de normalización,
stemming, detección de intenciones, entidades y catálogo de fraccionamientos
del chatbot previo. La interacción por consola se sustituye por Streamlit.
