
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from evaluacion.metricas import graficar_matriz
from evaluacion.evaluar_cnn import evaluar_cnn
from evaluacion.evaluar_intenciones import evaluar_intenciones
from evaluacion.evaluar_svm import evaluar_svm


ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# MOSTRAR RESULTADOS INDIVIDUALES
# ============================================================

def mostrar_resultado(resultado, nombre_modelo):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{resultado['accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{resultado['precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{resultado['recall']:.2%}"
    )

    c4.metric(
        "F1-score",
        f"{resultado['f1']:.2%}"
    )

    st.write(
        "Muestras evaluadas:",
        resultado["muestras"]
    )

    st.write(
        "Tiempo promedio:",
        f"{resultado['tiempo_promedio'] * 1000:.2f} ms"
    )

    # --------------------------------------------------------
    # Matriz de confusión
    # --------------------------------------------------------

    st.subheader("Matriz de confusión")

    fig = graficar_matriz(resultado)

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Reporte de clasificación
    # --------------------------------------------------------

    st.subheader("Reporte de clasificación")

    st.dataframe(
        resultado["reporte"].round(4)
    )

    # --------------------------------------------------------
    # Predicciones incorrectas
    # --------------------------------------------------------

    st.subheader("Predicciones incorrectas")

    df = resultado["detalle"]

    errores = df.loc[~df["correcto"]]

    if errores.empty:

        st.success(
            "No se encontraron predicciones incorrectas."
        )

    else:

        st.dataframe(errores)

    with st.expander("Ver todas las predicciones"):

        st.dataframe(df)

    # --------------------------------------------------------
    # Exportación de resultados
    # --------------------------------------------------------

    st.download_button(
        "Descargar resultados CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"evaluacion_{nombre_modelo}.csv",
        mime="text/csv",
        key=f"download_{nombre_modelo}"
    )


# ============================================================
# COMPARACIÓN DE ALGORITMOS DE ENTRENAMIENTO
# ============================================================

def mostrar_comparacion_entrenamiento():

    st.subheader(
        "Comparación de algoritmos de entrenamiento"
    )

    st.caption(
        "Resultados obtenidos durante el entrenamiento "
        "del clasificador de intenciones."
    )

    ruta = (
        ROOT
        / "modelos"
        / "comparacion_intenciones.csv"
    )

    if not ruta.exists():

        st.info(
            "Primero debes entrenar los modelos "
            "de intenciones."
        )

        return

    try:

        comparacion = pd.read_csv(ruta)

        columnas = [
            "Modelo",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ]

        faltantes = [
            columna
            for columna in columnas
            if columna not in comparacion.columns
        ]

        if faltantes:

            st.error(
                f"Columnas faltantes: {faltantes}"
            )

            return

        if comparacion.empty:

            st.warning(
                "El archivo de comparación está vacío."
            )

            return

        comparacion = comparacion.sort_values(
            "F1-score",
            ascending=False
        )

        st.dataframe(
            comparacion.round(4),
            hide_index=True
        )

        # Gráfica expresada en porcentajes

        datos_grafica = comparacion.set_index("Modelo")[
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score"
            ]
        ] * 100

        st.bar_chart(datos_grafica)

        mejor = comparacion.iloc[0]

        st.success(
            f"Mejor algoritmo según F1-score: "
            f"{mejor['Modelo']} | "
            f"F1-score: {mejor['F1-score']:.2%}"
        )

    except Exception as exc:

        st.error(
            f"No fue posible leer la comparación: {exc}"
        )


# ============================================================
# COMPARACIÓN DE MODELOS IMPLEMENTADOS
# ============================================================

def mostrar_comparacion_modelos():

    st.subheader("Comparación de modelos implementados")

    st.caption(
        "Resultados de las evaluaciones ejecutadas "
        "durante la sesión actual."
    )

    registros = []

    for nombre, resultado in (
        st.session_state.resultados_ia.items()
    ):

        registros.append({

            "Modelo": nombre,

            "Accuracy": resultado["accuracy"],

            "Precision": resultado["precision"],

            "Recall": resultado["recall"],

            "F1-score": resultado["f1"],

            "Muestras": resultado["muestras"],

            "Tiempo (ms)": (
                resultado["tiempo_promedio"] * 1000
            )

        })

    if not registros:

        st.info(
            "Ejecuta las evaluaciones para consultar "
            "los resultados comparativos."
        )

        return

    df = pd.DataFrame(registros)

    df = df.sort_values(
        "F1-score",
        ascending=False
    )

    st.dataframe(
        df.round(4),
        hide_index=True
    )

    columnas_metricas = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]

    st.bar_chart(
        df.set_index("Modelo")[columnas_metricas] * 100
    )

    st.subheader("Tiempo promedio de inferencia")

    st.bar_chart(
        df.set_index("Modelo")[["Tiempo (ms)"]]
    )

    st.download_button(
        "Descargar comparación de modelos",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="comparacion_modelos_elter.csv",
        mime="text/csv",
        key="descargar_comparacion_modelos"
    )


# ============================================================
# DASHBOARD PRINCIPAL
# ============================================================

def mostrar_evaluacion():

    # --------------------------------------------------------
    # Inicialización de variables de sesión
    # --------------------------------------------------------

    if "resultados_ia" not in st.session_state:

        st.session_state.resultados_ia = {}

    st.title("Evaluación de los Modelos Implementados")

    st.caption(
        "Panel de rendimiento de los modelos de ELTER"
    )

    # --------------------------------------------------------
    # Configuración de evaluadores
    # --------------------------------------------------------

    evaluadores = {

        "CNN": evaluar_cnn,

        "Intenciones Reglas": lambda: evaluar_intenciones(
            "reglas"
        ),

        "Intenciones ML": lambda: evaluar_intenciones(
            "entrenado"
        ),

        "Intenciones Hibrido": lambda: evaluar_intenciones(
            "hibrido"
        ),

        "SVM": evaluar_svm

    }

    # --------------------------------------------------------
    # Crear pestañas
    # --------------------------------------------------------

    tabs = st.tabs([

        "Resumen",

        "CNN",

        "Intenciones Reglas",

        "Intenciones ML",

        "Intenciones Hibrido",

        "Sentimientos SVM"

    ])

    # --------------------------------------------------------
    # Evaluaciones individuales
    # --------------------------------------------------------

    for nombre, tab in zip(evaluadores, tabs[1:]):

        with tab:

            st.subheader(f"Evaluación: {nombre}")

            if st.button(
                f"Ejecutar evaluación {nombre}",
                key=f"evaluar_{nombre}"
            ):

                try:

                    with st.spinner("Evaluando modelo..."):

                        resultado = evaluadores[nombre]()

                        st.session_state.resultados_ia[
                            nombre
                        ] = resultado

                    st.success("Evaluación completada.")

                except Exception as exc:

                    st.error(
                        f"Error de evaluación: {exc}"
                    )

            if nombre in st.session_state.resultados_ia:

                mostrar_resultado(
                    st.session_state.resultados_ia[nombre],
                    nombre_modelo=nombre
                )

    # --------------------------------------------------------
    # RESUMEN GENERAL
    # Fuera del ciclo for
    # --------------------------------------------------------

    with tabs[0]:

        mostrar_comparacion_entrenamiento()

        st.divider()

        mostrar_comparacion_modelos()