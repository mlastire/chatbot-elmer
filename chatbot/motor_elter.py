import re
import random
import unicodedata
import pandas as pd

import nltk
#nltk.download('punkt')
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer


# Es para traer el modulo de analisis de sentimientos
from pathlib import Path
from .sentimientos import AnalizadorSentimientos

BASE_DIR = Path(__file__).resolve().parents[1]

RUTA_MODELO = (
    BASE_DIR / "modelos" / "modelo_sentimientos.pkl"
)

analizador = AnalizadorSentimientos()
analizador.cargar(str(RUTA_MODELO))

# ------------------------------------------------------------
# 1. Configuración inicial de herramientas NLP
# ------------------------------------------------------------
    # Estas funciones son para normalizar texto que se ingresa en la conversación
tokenizer = RegexpTokenizer(r'\w+')
stemmer = SnowballStemmer("spanish") # Mi chatbot esta en español

def normalizar_texto(texto):
    """
    con esta función se pasa a minúsculas, se eliminan acentos y se quitan caracteres especiales.
    """
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def tokenizar_y_stem(texto):
    """
    Esta función separa palabras y aplica stemming para revisar variaciones morfológicas.
    """
    texto = normalizar_texto(texto)
    tokens = tokenizer.tokenize(texto)
    stems = [stemmer.stem(token) for token in tokens]
    return tokens, stems

# ------------------------------------------------------------
# 2. Definición de intenciones del chatbot
# ------------------------------------------------------------

# este diccionario me ayuda a clasificar las intenciones de los usuarios definir la forna de atendarlos

intenciones = {
    "saludo": {
        "ejemplos": [
            "hola", "buenos dias", "buenas tardes",
            "buenas noches", "que tal", "que onda"
        ],  # Es el saludo que pretendo brindar, defino a mi asistente virtual llamado Elter... derivado del El Terreno
        "respuestas": [
            "¡Hola! Bienvenido. Soy Elter y y te puedo ayudar a buscar el terreno ideal para tu casa.",
            "¡Hola! Gracias por tu interés en nuestros terrenos. Vamos a conocer qué buscas."
        ]
    },
# doy horarios de oficina de la inmobiliaria
    "consultar_horario": {
        "ejemplos": [
            "cual es su horario",
            "a que hora abren",
            "a que hora cierran",
            "horario de atencion",
            "trabajan los sabados",
            "¿horario de oficina?"
        ],
        "respuestas": [
            "Nuestro horario de oficina es de lunes a viernes de 9:00 a 16:00 hrs. Sábado y domingo previa cita."
        ]
    },
# actualmente solo se tienen inmuebles en dos desarrollos, aqui los promuevo con los usuarios
    "conocer_desarrollos": {
        "ejemplos": [
           "¿Que ubicaciones hay?",
           "¿En que fraccionamientos?",
           "En donde tiene terrenos",
           "¿que desarrollos inmobiliarios maneja?" 
        ],
        "respuestas": [
            """Actualmente contamos con inmuebles disponibles en:

- San Agustín, Hgo. Fracc Villas
- Omitlán, Hgo. Fracc Herradura

¿Cuál fraccionamiento te interesa?"""
        ]
    },
# En el precio le doy precio por metro cuadrado y el tamaño estandar del lote por desarrollo
    "consultar_precio": {
        "ejemplos": [
            "cuanto cuesta el metro cuadrado",
            "precio por metro",
            "precio del terreno",
            "valor de terreno",
            "cuanto cuesta un terreno",
            "precio en villas",
            "precio en herradura",
            "precio por m2",
            "costo del lote",
            "cuanto vale un lote"
        ],
        "respuestas": [
            "Te comparto información sobre nuestros terrenos.",
            "Con gusto te proporciono el dato del m² disponible."
        ]
    },
# Es posible que alguien sólo busque datos para contactarse, brindo la información
    "solicitar_contacto": {
        "ejemplos": [
            "algún número de telefono para contacto",
            "quiero datos de contacto",
            "a donde puedo marcar para atención personalizada"
        ],
        "respuestas": [
            "Nuestra línea de atención es 7717142523. Horario de lunes a viernes de 9:00 a 16:00 hrs. Correo: stylo.ksas@gmail.com"
        ]
    },
'''
Es en esta intención donde yo propondría integrar este agente a un modelo híbrido, que me permita por ejemplo
obtener los datos para agendar cita, o canalizar la llamada o redirigir la conversación a un agente de ventas
'''
    "solicitar_agente": {
        "ejemplos": [
            "¿hay algún asesor disponible?",
            "quiero agendar una visita",
            "¿cómo agendo una cita?",
            "quiero conocer los terrenos"
        ],
        "respuestas": [
            "Tomamos sus datos y a la brevedad un agente se pondrá en contacto con usted."
        ]
    },

    "despedida": {
        "ejemplos": [
            "gracias es todo",
            "hasta luego",
            "adios",
            "nos vemos",
            "eso es todo",
            "terminar"
        ],
        "respuestas": [
            "Gracias por comunicarte. ¡Que tengas un excelente día!",
            "Con gusto. Estoy disponible cuando necesites información."
        ]
    }
}

# ------------------------------------------------------------
# 3. Preparación de vocabulario por intención
# ------------------------------------------------------------

def construir_vocabulario_intenciones(intenciones):
    """
    Construye una representación basada en stems para cada intención.
    """
    vocabulario = {}

    for nombre_intencion, datos in intenciones.items():
        stems_intencion = []

        for ejemplo in datos["ejemplos"]:
            _, stems = tokenizar_y_stem(ejemplo)
            stems_intencion.extend(stems)

        vocabulario[nombre_intencion] = set(stems_intencion)

    return vocabulario

vocabulario_intenciones = construir_vocabulario_intenciones(intenciones)

# ------------------------------------------------------------
# 4. Detección de intención
# ------------------------------------------------------------
# aqui se valora la intención para llamar la respuesta adecuada
def detectar_intencion(mensaje):
    """
    Detecta la intención comparando stems del mensaje con el vocabulario
    de cada intención. Devuelve intención y puntuación.
    """
    _, stems_mensaje = tokenizar_y_stem(mensaje)
    stems_mensaje = set(stems_mensaje)

    puntajes = {}

    for intencion, stems_intencion in vocabulario_intenciones.items():
        coincidencias = stems_mensaje.intersection(stems_intencion)
        puntajes[intencion] = len(coincidencias)

    mejor_intencion = max(puntajes, key=puntajes.get)
    mejor_puntaje = puntajes[mejor_intencion]

    if mejor_puntaje == 0:
        return "desconocida", 0

    return mejor_intencion, mejor_puntaje

# ------------------------------------------------------------
# 5. Detección básica de entidades
# ------------------------------------------------------------
# aqui puedo ir agregando los fraccionamientos que se comercializan
catalogo_fraccionamientos = {
    "villas": {
        "nombre": "Villas de San Agustín",
        "precio_m2": 5000,
        "m2": 200
    },
    "san agustin": {
        "nombre": "Villas de San Agustín",
        "precio_m2": 5000,
        "m2": 200
    },
    "herradura": {
        "nombre": "Herradura",
        "precio_m2": 4000,
        "m2": 500
    },
    "omitlan": {
        "nombre": "Herradura",
        "precio_m2": 4000,
        "m2": 500
    }
}

def detectar_entidades(mensaje: str):

    texto = normalizar_texto(mensaje)

    entidades = {
        "fraccionamiento": None,
        "precio_m2": None,
        "m2": None
    }

    for clave in sorted(catalogo_fraccionamientos, key=len, reverse=True):

        if clave in texto:

            datos = catalogo_fraccionamientos[clave]

            entidades["fraccionamiento"] = datos["nombre"]
            entidades["precio_m2"] = datos["precio_m2"]
            entidades["m2"] = datos["m2"]

            break

    return entidades
# ------------------------------------------------------------
# 6. Generación de respuesta
# ------------------------------------------------------------

# Función para generar las respuestas


def generar_respuesta(mensaje):

    # 1. Clasificación de intención actual
    intencion, puntaje = detectar_intencion(mensaje)

    # 2. Identificación de entidades
    entidades = detectar_entidades(mensaje)

    # 3. Análisis de sentimientos
    sentimiento = analizador.analizar(mensaje)

    # 4. Generación de respuesta original
    if intencion == "desconocida":

        respuesta = "No entendí tu consulta."

    elif intencion == "consultar_precio":

        if entidades["fraccionamiento"] is not None:

            respuesta = (
                f"El precio en {entidades['fraccionamiento']} "
                f"es de ${entidades['precio_m2']:,.0f} MXN por m² "
                f"y la superficie del lote es {entidades['m2']} m2."
            )

        else:

            respuesta = (
                "¿Qué fraccionamiento te interesa? "
                "Villas de San Agustín o Herradura."
            )

    elif intencion == "solicitar_agente":

        respuesta = random.choice(
            intenciones["solicitar_agente"]["respuestas"]
        )

    elif intencion == "despedida":

        respuesta = random.choice(
            intenciones["despedida"]["respuestas"]
        )

    else:

        respuesta = random.choice(
            intenciones[intencion]["respuestas"]
        )

    # 5. Adaptación emocional
    if sentimiento == "negativo":

        if intencion == "consultar_precio":

            respuesta += (
                "\n¿El precio es el principal inconveniente? "
                "Podemos revisar otras alternativas."
            )

        elif intencion == "desconocida":

            respuesta = (
                "Entiendo que algo podría no estar cumpliendo "
                "tus expectativas. ¿Me puedes comentar qué sucede?"
            )

    # 6. Resultado integrado
    return {
        "intencion": intencion,
        "puntaje": puntaje,
        "sentimiento": sentimiento,
        "entidades": entidades,
        "respuesta": respuesta
    }

    
    # con este diccionario y la función se puede identificar el fracc en la conversación

alias_fraccionamientos = {
    "villas de san agustin": [
        "villas",
        "san agustin",
        "villas san agustin"
    ],
    "herradura": [
        "herradura",
        "fracc herradura",
        "omitlan"
    ]
}
def detectar_fraccionamiento(mensaje):

    texto = normalizar_texto(mensaje)

    for nombre, aliases in alias_fraccionamientos.items():

        if nombre in texto:
            return nombre

        for alias in aliases:
            if alias in texto:
                return nombre

    return None
# ------------------------------------------------------------
# 7. Inicio Chatbot
# ------------------------------------------------------------
contexto_usuario = {
    "fraccionamiento": None
}

def iniciar_chatbot():
    
    historial = []
    
    print("=" * 55)   
    print("   ASISTENTE VIRTUAL - VENTA DE TERRENOS")
    print("=" * 55)
    print("Escribe 'salir' para terminar.\n")
    print("Chatbot: Puedes preguntarme por horarios de atención y contacto, ubicaciones disponibles y precios.")
    

    while True:
        mensaje_usuario = input("Usuario: ")

        if normalizar_texto(mensaje_usuario) == "salir":
            print("Chatbot: Gracias por comunicarte. ¡Hasta pronto!")
            break
    

        resultado = generar_respuesta(mensaje_usuario)

        historial.append({
        "mensaje_usuario": mensaje_usuario,
        "intencion_detectada": resultado["intencion"],
        "sentimiento": resultado["sentimiento"],
        "puntaje": resultado["puntaje"],
        "entidades": resultado["entidades"],
        "respuesta": resultado["respuesta"]
    })

        print(f"Chatbot: {resultado['respuesta']}\n")

    return pd.DataFrame(historial)








# ============================================================
# Evaluación básica del chatbot
# ============================================================
def ejecutar_evaluacion():

    casos_prueba = [
        {"mensaje": "hola buenos dias", "intencion_esperada": "saludo"},
        {"mensaje": "cual es su horario de atencion", "intencion_esperada": "consultar_horario"},
        {"mensaje": "quiero saber que ubicaciones tiene", "intencion_esperada": "conocer_desarrollos"},
        {"mensaje": "costo de terreno en Villas", "intencion_esperada": "consultar_precio"},
        {"mensaje": "datos de contacto ", "intencion_esperada": "solicitar_contacto"},
        {"mensaje": "otorgan credito?", "intencion_esperada": "desconocida"}, # dar condiciones de pago podría ser incorporado posteriormente
        {"mensaje": "gracias hasta luego", "intencion_esperada": "despedida"},
        {"mensaje": "No me convence el precio", "intencion_esperada": "consultar_precio"}
        
    ]

    resultados = []

    for caso in casos_prueba:
        resultado = generar_respuesta(caso["mensaje"])
        resultados.append({
            "mensaje": caso["mensaje"],
            "intencion_esperada": caso["intencion_esperada"],
            "intencion_detectada": resultado["intencion"],
            "correcto": caso["intencion_esperada"] == resultado["intencion"],
            "sentimiento": resultado["sentimiento"],
            "respuesta": resultado["respuesta"]
        })

    df_resultados = pd.DataFrame(resultados)

    precision = df_resultados["correcto"].mean()
    tasa_fallback = (df_resultados["intencion_detectada"] == "desconocida").mean()

    print("Resultados de evaluación")
    print("------------------------")
    print(f"Precisión de intención: {precision:.2%}")
    print(f"Tasa de fallback: {tasa_fallback:.2%}")


    df_resultados
    print (df_resultados)
    return df_resultados


if __name__ == "__main__":

    ejecutar_evaluacion()

    analizador.evaluar("datos_sentimientos.csv")

    historial_chat = iniciar_chatbot()

    print(historial_chat)