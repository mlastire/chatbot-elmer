import random
import re
import unicodedata
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

from pathlib import Path
from .sentimientos import AnalizadorSentimientos


import logging

from chatbot.clasificador_intenciones import (
    obtener_clasificador
)

logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURACIÓN DEL MODELO DE SENTIMIENTOS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RUTA_MODELO_SENTIMIENTOS = (
    BASE_DIR / "modelos" / "modelo_sentimientos.pkl"
)

analizador = AnalizadorSentimientos()

if not RUTA_MODELO_SENTIMIENTOS.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {RUTA_MODELO_SENTIMIENTOS}"
    )

analizador.cargar(str(RUTA_MODELO_SENTIMIENTOS))

tokenizer = RegexpTokenizer(r"\w+")
stemmer = SnowballStemmer("spanish")

def normalizar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()

def tokenizar_y_stem(texto: str):
    tokens = tokenizer.tokenize(normalizar_texto(texto))
    return tokens, [stemmer.stem(t) for t in tokens]

intenciones = {
    "saludo": {
        "ejemplos": ["hola", "buenos dias", "buenas tardes", "buenas noches", "que tal", "que onda"],
        "respuestas": [
            "¡Hola! Soy Elter y puedo ayudarte a encontrar el terreno ideal.",
            "¡Hola! Gracias por tu interés. Cuéntame qué tipo de terreno buscas."
        ],
    },
    "consultar_horario": {
        "ejemplos": ["cual es su horario", "a que hora abren", "a que hora cierran",
                     "horario de atencion", "trabajan los sabados"],
        "respuestas": ["Nuestro horario es de lunes a viernes de 9:00 a 16:00 hrs. "
                       "Sábados y domingos atendemos previa cita."],
    },
    "conocer_desarrollos": {
        "ejemplos": ["que ubicaciones hay", "en que fraccionamientos", "donde tiene terrenos",
                     "que desarrollos inmobiliarios maneja"],
        "respuestas": ["Actualmente contamos con terrenos en:\n\n"
                       "- Villas de San Agustín, San Agustín, Hidalgo.\n"
                       "- Herradura, Omitlán, Hidalgo.\n\n¿Cuál te interesa?"],
    },
    "consultar_precio": {
        "ejemplos": ["cuanto cuesta el metro cuadrado", "precio por metro", "precio del terreno",
                     "valor de terreno", "cuanto cuesta un terreno", "precio en villas",
                     "precio en herradura", "precio por m2", "costo del lote", "cuanto vale un lote"],
        "respuestas": ["Con gusto te comparto la información de precios."],
    },
    "consultar_m2": {
        "ejemplos": ["cuantos metros tiene", "superficie del lote", "medidas del terreno",
                     "cuantos m2", "metros cuadrados"],
        "respuestas": ["Te comparto la superficie de referencia de nuestros lotes."],
    },
    "solicitar_contacto": {
        "ejemplos": ["telefono de contacto", "quiero datos de contacto", "a donde puedo marcar",
                     "numero de telefono"],
        "respuestas": ["Nuestra línea de atención es 7717142523. Horario de lunes a viernes "
                       "de 9:00 a 16:00 hrs. Correo: stylo.ksas@gmail.com"],
    },
    "solicitar_agente": {
        "ejemplos": ["quiero agendar una visita", "como agendo una cita", "quiero conocer los terrenos",
                     "quiero visitar", "agendar cita", "hacer una cita", "quiero un asesor",
                     "hay algun asesor disponible"],
        "respuestas": ["¡Claro! Vamos a registrar tu visita. Completa los datos de la cita "
                       "en el formulario que aparecerá a continuación."],
    },
    "despedida": {
        "ejemplos": ["gracias es todo", "hasta luego", "adios", "nos vemos", "eso es todo", "terminar"],
        "respuestas": ["Gracias por comunicarte. ¡Que tengas un excelente día!",
                       "Con gusto. Aquí estaré cuando necesites información."],
    },
}

def construir_vocabulario_intenciones():
    vocab = {}
    for nombre, datos in intenciones.items():
        stems = []
        for ejemplo in datos["ejemplos"]:
            _, s = tokenizar_y_stem(ejemplo)
            stems.extend(s)
        vocab[nombre] = set(stems)
    return vocab

vocabulario_intenciones = construir_vocabulario_intenciones()

catalogo_fraccionamientos = {
    "villas": {"nombre": "Villas de San Agustín", "precio_m2": 5000, "m2": 200, "ubicacion": (
            "Circuito de la Concepción SN, "
            "San Agustín Tlaxiaca, Hidalgo, CP 42162"
        )},
    "san agustin": {"nombre": "Villas de San Agustín", "precio_m2": 5000, "m2": 200,"ubicacion": (
            "Circuito de la Concepción SN, "
            "San Agustín Tlaxiaca, Hidalgo, CP 42162"
        )},
    "villas de san agustin": {"nombre": "Villas de San Agustín", "precio_m2": 5000, "m2": 200,"ubicacion": (
            "Circuito de la Concepción SN, "
            "San Agustín Tlaxiaca, Hidalgo, CP 42162"
        )},
    "herradura": {"nombre": "Herradura", "precio_m2": 4000, "m2": 500, "ubicacion": (
            "Carretera México Laredo Km 25, "
            "Omitlán, Hidalgo, CP 42084"
        )},
    "omitlan": {"nombre": "Herradura", "precio_m2": 4000, "m2": 500,  "ubicacion": (
            "Carretera México Laredo Km 25, "
            "Omitlán, Hidalgo, CP 42084"
        )}
}

def detectar_intencion_reglas(mensaje: str):
    _, stems = tokenizar_y_stem(mensaje)
    stems = set(stems)
    puntajes = {k: len(stems.intersection(v)) for k, v in vocabulario_intenciones.items()}
    mejor = max(puntajes, key=puntajes.get)
    puntaje = puntajes[mejor]
    if puntaje == 0:
        return "desconocida", 0
    return mejor, puntaje

UMBRAL_INTENCION = 0.45


def detectar_intencion(mensaje, umbral=UMBRAL_INTENCION):
    r = obtener_clasificador().predecir(mensaje, umbral)
    return r['intencion'], r['confianza']


def detectar_entidades(mensaje):
    texto = normalizar_texto(mensaje)

    entidades = {
        "fraccionamiento": None,
        "precio_m2": None,
        "m2": None,
        "ubicacion": None
    }

    for clave in sorted(
        catalogo_fraccionamientos,
        key=len,
        reverse=True
    ):
        if clave in texto:
            datos = catalogo_fraccionamientos[clave]

            entidades["fraccionamiento"] = datos["nombre"]
            entidades["precio_m2"] = datos["precio_m2"]
            entidades["m2"] = datos["m2"]
            entidades["ubicacion"] = datos.get("ubicacion")
            break

    return entidades

def detectar_fraccionamiento(mensaje: str):
    return detectar_entidades(mensaje)["fraccionamiento"]

def generar_respuesta(mensaje: str, umbral=UMBRAL_INTENCION):
    resultado, _ = generar_respuesta_contextual(mensaje, {}, umbral)
    return resultado


def generar_respuesta_contextual(mensaje, contexto=None, umbral=UMBRAL_INTENCION):
    if contexto is None:
        contexto = {}
    texto = normalizar_texto(mensaje.replace("²", "2"))
    entidades = detectar_entidades(mensaje)
    fraccionamiento = entidades.get("fraccionamiento")
    pendiente = contexto.get("consulta_pendiente")
    sentimiento = analizador.analizar(mensaje)
    meta = dict(metodo="regla/contexto", confianza=None, aceptado=None,
                umbral=umbral, intencion_original=None)
    intencion = None
    if texto in {"salir", "adios", "hasta luego", "terminar", "finalizar",
                 "cerrar chat", "fin", "bye"}:
        intencion = "despedida"
    elif fraccionamiento and pendiente and texto in catalogo_fraccionamientos:
        intencion = pendiente
    else:
        # Coincidencias exactas, no similitud por palabras sueltas.
        for nombre, datos in intenciones.items():
            if texto in {normalizar_texto(e) for e in datos["ejemplos"]}:
                intencion = nombre
                break
        if intencion is None and (fraccionamiento or contexto.get("fraccionamiento")):
            if re.search(r"\b(ubicacion|domicilio|direccion|donde|ubicado|ubicada|llegar)\b", texto):
                intencion = "consultar_ubicacion"
        if intencion is None and texto in {"ubicacion", "domicilio", "direccion", "donde estan"}:
            intencion = "consultar_ubicacion"
    if intencion is None:
        try:
            meta = obtener_clasificador().predecir(mensaje, umbral)
            intencion = meta["intencion"]
        except Exception:
            logger.exception("No fue posible ejecutar el modelo de intenciones")
            intencion = "desconocida"
            meta = dict(metodo="error ML", confianza=None, aceptado=False,
                        umbral=umbral, intencion_original=None)

    if intencion == "despedida":
        contexto.clear()
        respuesta = ("¡Gracias por comunicarte con Elter! 🏡 Fue un gusto atenderte. "
                     "¡Hasta pronto!")
    elif intencion in {"consultar_precio", "consultar_m2", "consultar_ubicacion"}:
        if not fraccionamiento:
            fraccionamiento = contexto.get("fraccionamiento")
            if fraccionamiento:
                for datos in catalogo_fraccionamientos.values():
                    if datos["nombre"] == fraccionamiento:
                        entidades = dict(fraccionamiento=datos["nombre"], precio_m2=datos["precio_m2"],
                                         m2=datos["m2"], ubicacion=datos.get("ubicacion"))
                        break
        if not fraccionamiento:
            contexto["consulta_pendiente"] = intencion
            respuesta = "¿Qué fraccionamiento te interesa? Villas de San Agustín o Herradura."
        else:
            contexto["fraccionamiento"] = fraccionamiento
            contexto["consulta_pendiente"] = None
            if intencion == "consultar_precio":
                respuesta = f"El precio en {fraccionamiento} es de ${entidades['precio_m2']:,.0f} MXN por m²."
            elif intencion == "consultar_m2":
                respuesta = f"En {fraccionamiento}, la superficie de referencia es de {entidades['m2']:,.0f} m²."
            else:
                respuesta = f"{fraccionamiento} se encuentra en: {entidades.get('ubicacion') or 'Dirección pendiente de confirmar'}."
    elif intencion in intenciones:
        respuesta = random.choice(intenciones[intencion]["respuestas"])
        if fraccionamiento:
            contexto["fraccionamiento"] = fraccionamiento
        if intencion == "solicitar_agente":
            contexto["consulta_pendiente"] = None
    else:
        intencion = "desconocida"
        respuesta = ("No entendí tu consulta. Puedes preguntarme por precios, "
                     "superficies, ubicaciones o solicitar una cita.")
    if sentimiento == "negativo" and intencion != "despedida":
        if intencion == "consultar_precio":
            respuesta += "\n\nEntiendo que el precio es importante. Podemos revisar alternativas según tu presupuesto."
        elif intencion == "desconocida":
            respuesta = "Entiendo tu inquietud. ¿Puedes contarme qué información necesitas?"
        else:
            respuesta += "\n\nEstoy aquí para ayudarte."
    resultado = {**meta, "intencion": intencion, "puntaje": meta.get("confianza"),
                 "sentimiento": sentimiento, "entidades": entidades, "respuesta": respuesta}
    return resultado, contexto
