import streamlit as st
import pandas as pd

from chatbot.clasificador_intenciones import (
    ClasificadorIntenciones
)


st.set_page_config(
    page_title="ELTER - Clasificador de intenciones",
    page_icon="🤖",
    layout="wide"
)


@st.cache_resource
def cargar_clasificador():

    return ClasificadorIntenciones()


clasificador = cargar_clasificador()


st.title("🤖 ELTER Inmobiliario")

st.subheader("Laboratorio de clasificación de intenciones")


# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

st.sidebar.header("Configuración del modelo")

st.sidebar.write("Modelo:", clasificador.nombre)

st.sidebar.write("Versión:", clasificador.version)

st.sidebar.write(
    "Intenciones:",
    len(clasificador.clases)
)

umbral = st.sidebar.slider(
    "Umbral de confianza",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05
)

st.sidebar.metric(
    "Umbral seleccionado",
    f"{umbral:.0%}"
)


# --------------------------------------------------
# CAPTURA DEL MENSAJE
# --------------------------------------------------

mensaje = st.text_input(
    "Escribe un mensaje",
    placeholder="¿Cuánto cuesta un terreno?"
)


# --------------------------------------------------
# CLASIFICACIÓN
# --------------------------------------------------

if mensaje.strip():

    resultado = clasificador.predecir(
        mensaje,
        umbral=umbral
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Confianza",
        f"{resultado['confianza']:.2%}"
    )

    col2.metric(
        "Umbral",
        f"{umbral:.0%}"
    )

    col3.metric(
        "Estado",
        "Aceptado"
        if resultado["aceptado"]
        else "Rechazado"
    )

    st.progress(resultado["confianza"])

    st.write(
        "**Predicción original:**",
        resultado["intencion_original"]
    )

    st.write(
        "**Intención final:**",
        resultado["intencion"]
    )

    if resultado["aceptado"]:

        st.success("Predicción aceptada")

    else:

        st.warning(
            "Confianza insuficiente. "
            "ELTER debe solicitar una aclaración."
        )

    # ----------------------------------------------
    # PROBABILIDADES POR INTENCIÓN
    # ----------------------------------------------

    probabilidades = (
        clasificador.obtener_probabilidades(mensaje)
    )

    df = pd.DataFrame(
        probabilidades.items(),
        columns=["Intención", "Probabilidad"]
    )

    df = df.sort_values(
        "Probabilidad",
        ascending=False
    )

    st.subheader("Distribución de probabilidades")

    st.bar_chart(
        df.set_index("Intención")
    )

    df["Probabilidad"] = df["Probabilidad"].map(
        lambda x: f"{x:.2%}"
    )

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )