import random
import re
import unicodedata
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

from pathlib import Path
from .sentimientos import AnalizadorSentimientos


import logging

from chatbot.clasificador_intenciones import (
    clasificar_intencion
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

from .sentimientos import AnalizadorSentimientos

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

USAR_MODELO_ENTRENADO = False

UMBRAL_INTENCION = 0.65


def detectar_intencion(mensaje):

    if not USAR_MODELO_ENTRENADO:

        return detectar_intencion_reglas(mensaje)

    # Conservar comandos explícitos de salida

    if mensaje.strip().lower() in {
        "salir", "terminar", "adios", "adiós"
    }:

        return "despedida", 1.0

    try:

        intencion, confianza = clasificar_intencion(
            mensaje
        )

        categorias_validas = (
            set(intenciones.keys()) | {"desconocida"}
        )

        if (
            confianza >= UMBRAL_INTENCION
            and intencion in categorias_validas
        ):

            return intencion, confianza

    except Exception:

        logger.exception(
            "No fue posible ejecutar el modelo de intenciones"
        )

    # Respaldo basado en reglas

    return detectar_intencion_reglas(mensaje)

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

def generar_respuesta(mensaje: str):

    # --------------------------------------------------------
    # 1. Detectar intención
    # --------------------------------------------------------

    intencion, puntaje = detectar_intencion(mensaje)

    # --------------------------------------------------------
    # 2. Detectar entidades
    # --------------------------------------------------------

    entidades = detectar_entidades(mensaje)

    # --------------------------------------------------------
    # 3. Analizar sentimiento mediante SVM
    # --------------------------------------------------------

    sentimiento = analizador.analizar(mensaje)

    # --------------------------------------------------------
    # 4. Generar respuesta según intención
    # --------------------------------------------------------

    if intencion == "desconocida":

        respuesta = (
            "No entendí tu consulta. Puedes preguntarme por "
            "precios, superficies, ubicaciones o solicitar una cita."
        )

    elif intencion == "consultar_precio":

        if entidades["fraccionamiento"]:

            respuesta = (
                f"El precio en {entidades['fraccionamiento']} "
                f"es de ${entidades['precio_m2']:,.0f} MXN por m². "
                f"La superficie de referencia es "
                f"{entidades['m2']} m²."
            )

        else:

            respuesta = (
                "¿Qué fraccionamiento te interesa? "
                "Villas de San Agustín o Herradura."
            )

    elif intencion == "consultar_m2":

        if entidades["fraccionamiento"]:

            respuesta = (
                f"Los lotes de referencia en "
                f"{entidades['fraccionamiento']} "
                f"tienen {entidades['m2']} m²."
            )

        else:

            respuesta = (
                "¿Qué fraccionamiento te interesa? "
                "Villas de San Agustín o Herradura."
            )

    else:

        respuesta = random.choice(
            intenciones[intencion]["respuestas"]
        )
        
        
            # Adaptar la respuesta según el sentimiento
    if sentimiento == "negativo":

        if intencion == "consultar_precio":
            respuesta += (
                "\n\nEntiendo que el precio es importante. "
                "Podemos revisar alternativas según tu presupuesto."
            )

        elif intencion == "desconocida":
            respuesta = (
                "Entiendo tu inquietud. "
                "¿Puedes contarme qué información necesitas?"
            )

        else:
            respuesta += (
                "\n\nEstoy aquí para ayudarte."
            )

    return {
        "intencion": intencion,
        "puntaje": puntaje,
        "sentimiento": sentimiento,
        "entidades": entidades,
        "respuesta": respuesta
    }
        
        
        
        
def generar_respuesta_contextual(mensaje, contexto=None):

    if contexto is None:
        contexto = {}

    texto = normalizar_texto(mensaje).strip()
    entidades = detectar_entidades(mensaje)
    
    # Detectar despedida antes de procesar otras intenciones
    palabras_salida = {
        "salir",
        "adios",
        "hasta luego",
        "terminar",
        "finalizar",
        "cerrar chat",
        "fin",
        "bye"
    }

    if texto in palabras_salida:
        contexto.clear()

        resultado = {
            "intencion": "despedida",
            "puntaje": 1.0,
            "sentimiento": analizador.analizar(mensaje),
            "entidades": {},
            "respuesta": (
                "¡Gracias por comunicarte con Elter! 🏡 "
                "Fue un gusto atenderte. "
                "Cuando necesites información sobre nuestros "
                "desarrollos, estaré aquí para ayudarte. "
                "¡Hasta pronto!"
            )
        }

        return resultado, contexto

    fraccionamiento = entidades.get("fraccionamiento")
    pendiente = contexto.get("consulta_pendiente")

    palabras_precio = {
        "precio", "precios", "costo", "cuesta",
        "costos", "valor", "cotizacion"
    }

    palabras_m2 = {
        "m2", "metros", "superficie",
        "tamano", "dimension"
    }
    palabras_ubicacion = {
        "ubicacion",
        "domicilio",
        "direccion",
        "donde",
        "ubicado",
        "ubicada",
        "llegar"
    }
    tokens = set(texto.split())

    # Detectar la consulta actual
    if tokens & palabras_precio:
        intencion = "consultar_precio"

    elif tokens & palabras_m2:
        intencion = "consultar_m2"

    elif tokens & palabras_ubicacion:
        intencion = "consultar_ubicacion"

    elif fraccionamiento and pendiente:
        intencion = pendiente

    else:
        intencion = None

    # Utilizar el motor original para otras intenciones
    if intencion is None:

        resultado = generar_respuesta(mensaje)

        if resultado is None:
            resultado = {
                "intencion": "desconocida",
                "puntaje": 0.0,
                "sentimiento": analizador.analizar(mensaje),
                "entidades": entidades,
                "respuesta": (
                    "Puedo ayudarte con precios, superficies, "
                    "ubicaciones y citas. ¿Qué información necesitas?"
                )
            }

        return resultado, contexto

    # Recuperar el último fraccionamiento
    if not fraccionamiento:

        fraccionamiento = contexto.get("fraccionamiento")

        if fraccionamiento:

            for datos in catalogo_fraccionamientos.values():

                if datos["nombre"] == fraccionamiento:
                    entidades = {
                        "fraccionamiento": datos["nombre"],
                        "precio_m2": datos["precio_m2"],
                        "m2": datos["m2"]
                    }
                    break

    # Si no se conoce el fraccionamiento
    if not fraccionamiento:

        contexto["consulta_pendiente"] = intencion

        respuesta = (
            "¿Qué fraccionamiento te interesa? "
            "Villas de San Agustín o Herradura."
        )

    else:

        contexto["fraccionamiento"] = fraccionamiento
        contexto["consulta_pendiente"] = None

        if intencion == "consultar_precio":

            precio = entidades["precio_m2"]

            respuesta = (
                f"E l precio en {fraccionamiento} "
                f"es de ${precio:,.0f} MXN por m²."
            )

        elif intencion == "consultar_m2":

            superficie = entidades["m2"]

            respuesta = (
                f"En {fraccionamiento}, la superficie "
                f"de referencia es de {superficie:,.0f} m²."
            )

        elif intencion == "consultar_ubicacion":

            ubicacion = entidades.get("ubicacion")

            if ubicacion:
                respuesta = (
                    f"{fraccionamiento} se encuentra en: "
                    f"{ubicacion}."
                )
            else:
                respuesta = (
                    "Por el momento no tengo registrada "
                    "la dirección de ese desarrollo."
                )

        else:

            superficie = entidades["m2"]

            respuesta = (
                f"En {fraccionamiento}, la superficie "
                f"de referencia es de {superficie:,.0f} m²."
            )

    resultado = {
        "intencion": intencion,
        "puntaje": 1.0,
        "sentimiento": analizador.analizar(mensaje),
        "entidades": entidades,
        "respuesta": respuesta
    }

    return resultado, contexto

    # --------------------------------------------------------
    # 5. Adaptar respuesta al sentimiento
    # --------------------------------------------------------

    if sentimiento == "negativo":

        if intencion == "consultar_precio":

            respuesta += (
                "\n\nEntiendo que el precio puede ser un factor "
                "importante. Podemos revisar otras alternativas "
                "que se ajusten a tu presupuesto."
            )

        elif intencion == "desconocida":

            respuesta = (
                "Entiendo que algo podría no estar cumpliendo "
                "tus expectativas. ¿Me puedes comentar qué sucede?"
            )

        else:

            respuesta += (
                "\n\nEstoy aquí para ayudarte. "
                "Cuéntame cómo podemos mejorar tu experiencia."
            )

    # --------------------------------------------------------
    # 6. Devolver resultado integrado
    # --------------------------------------------------------

    return {
        "intencion": intencion,
        "puntaje": puntaje,
        "sentimiento": sentimiento,
        "entidades": entidades,
        "respuesta": respuesta
    }
