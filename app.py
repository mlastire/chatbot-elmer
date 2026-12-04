import os
from datetime import date, time, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from chatbot.motor_chatbot import generar_respuesta_contextual
from citas.gestor_citas import inicializar_db, registrar_cita, listar_citas, actualizar_cita, ROOT
from citas.bitacora import exportar_bitacora
from vision.clasificador_vehiculos import clasificar_vehiculo
from evaluacion.dashboard import mostrar_evaluacion

from pathlib import Path


from seguridad.autenticacion import (
    verificar_acceso,
    cerrar_sesion
)





st.set_page_config(page_title="ELTER | Asistente inmobiliario", page_icon="🏡", layout="wide")
inicializar_db()

FRACCIONAMIENTOS = ["Villas de San Agustín", "Herradura"]


def mostrar_chat():
    st.title("🏡 ELTER | Asistente inmobiliario")
    st.caption("Consulta nuestros desarrollos y agenda una visita.")

    # Inicializar las variables de sesión
    if "contexto_chat" not in st.session_state:
        st.session_state.contexto_chat = {}

    if "mensajes" not in st.session_state:
        st.session_state.mensajes = [
            {
                "role": "assistant",
                "content": (
                    "¡Hola! Soy Elter. Puedo ayudarte con precios, "
                    "superficies, ubicaciones y citas. "
                    "¿En qué puedo ayudarte?"
                )
            }
        ]

    if "mostrar_formulario_cita" not in st.session_state:
        st.session_state.mostrar_formulario_cita = False

    if "conversacion_finalizada" not in st.session_state:
        st.session_state.conversacion_finalizada = False

    # Mostrar historial una sola vez
    for m in st.session_state.mensajes:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Mostrar botón cuando finalice la conversación
    if st.session_state.conversacion_finalizada:
        st.success("La conversación ha finalizado.")

        if st.button("🔄 Iniciar nueva conversación"):
            st.session_state.mensajes = [
                {
                    "role": "assistant",
                    "content": (
                        "¡Hola! Soy Elter. "
                        "¿En qué puedo ayudarte?"
                    )
                }
            ]
            st.session_state.contexto_chat = {}
            st.session_state.conversacion_finalizada = False
            st.session_state.mostrar_formulario_cita = False
            st.rerun()

    # Entrada única de mensajes
    mensaje = st.chat_input(
        "Escribe tu mensaje...",
        disabled=st.session_state.conversacion_finalizada
    )

    if mensaje:
        st.session_state.mensajes.append({
            "role": "user",
            "content": mensaje
        })

        resultado, st.session_state.contexto_chat = (
            generar_respuesta_contextual(
                mensaje,
                st.session_state.contexto_chat
            )
        )

        if resultado["intencion"] == "despedida":
            st.session_state.conversacion_finalizada = True
            st.session_state.mostrar_formulario_cita = False

        elif resultado["intencion"] == "solicitar_agente":
            st.session_state.mostrar_formulario_cita = True

        st.session_state.mensajes.append({
            "role": "assistant",
            "content": resultado["respuesta"],
            "intencion": resultado.get("intencion"),
            "sentimiento": resultado.get("sentimiento"),
            "puntaje": resultado.get("puntaje")
        })

        st.rerun()

    #  FORMULARIO DE CITAS AQU


    if st.session_state.mostrar_formulario_cita:
        st.divider()
        st.subheader("📅 Solicita tu visita")
        st.info("Completa tus datos y carga una fotografía del vehículo en el que llegarás.")
        with st.form("formulario_cita", clear_on_submit=False):
            c1, c2 = st.columns(2)
            nombre = c1.text_input("Nombre completo *")
            telefono = c2.text_input("Teléfono de contacto *")
            fraccionamiento = st.selectbox("Fraccionamiento *", FRACCIONAMIENTOS)
            c3, c4 = st.columns(2)
            fecha_cita = c3.date_input("Día de visita", min_value=date.today())
            hora_cita = c4.time_input("Hora de visita", value=time(11, 0), step=1800)
            imagen = st.file_uploader(
                "Fotografía del vehículo *",
                type=["jpg", "jpeg", "png", "webp"],
                help="Carga una fotografía clara del vehículo completo."
            )
            consentimiento = st.checkbox(
                "Autorizo el uso de esta fotografía exclusivamente para organizar y verificar mi acceso a la visita."
            )
            enviar = st.form_submit_button("Registrar cita", type="primary")

        if enviar:
            errores = []
            if not nombre.strip():
                errores.append("Escribe tu nombre.")
            if not telefono.strip() or len(telefono.strip()) < 8:
                errores.append("Ingresa un teléfono válido.")
            if fecha_cita < date.today():
                errores.append("La fecha no puede estar en el pasado.")
            if not imagen:
                errores.append("Carga la fotografía del vehículo.")
            if not consentimiento:
                errores.append("Necesitamos tu autorización para utilizar la fotografía.")

            if errores:
                for e in errores:
                    st.error(e)
            else:
                with st.spinner("Analizando fotografía y registrando cita..."):
                    tipo, confianza, estado_modelo = clasificar_vehiculo(imagen)
                    datos = {
                        "nombre_cliente": nombre,
                        "telefono": telefono,
                        "fraccionamiento": fraccionamiento,
                        "fecha_cita": fecha_cita,
                        "hora_cita": hora_cita,
                        "imagen": imagen,
                        "tipo_vehiculo": tipo,
                        "confianza_modelo": confianza,
                    }
                    try:
                        folio = registrar_cita(datos)
                        st.session_state.mostrar_formulario_cita = False
                        st.session_state.mensajes.append({
                            "role": "assistant",
                            "content": (
                                f"¡Tu visita quedó registrada!\n\n"
                                f"**Folio:** `{folio}`\n\n"
                                f"- Fraccionamiento: {fraccionamiento}\n"
                                f"- Fecha: {fecha_cita.strftime('%d/%m/%Y')}\n"
                                f"- Hora: {hora_cita.strftime('%H:%M')}\n"
                                f"- Vehículo identificado: **{tipo}**\n"
                                f"- Confianza de clasificación: "
                                f"**{confianza:.2%}**\n\n"
                                    if confianza is not None
                                    else f"- Vehículo: **{tipo}** (revisión pendiente)\n\n"
                                "Conserva tu folio para presentarlo al llegar. "
                                "La asignación de vendedor está pendiente."
                            )
                        })
                        st.rerun()
                    except Exception as exc:
                        st.error(f"No fue posible registrar la cita: {exc}")

def panel_administrativo():
    st.title("🔐 Administración de citas")
    st.caption("Acceso exclusivo para personal administrativo.")

    clave_configurada = os.getenv("ELTER_ADMIN_PASSWORD")
    if not clave_configurada:
        st.error("Configura la variable de entorno ELTER_ADMIN_PASSWORD antes de habilitar el panel.")
        st.code(
            '$env:ELTER_ADMIN_PASSWORD="una_clave_segura"',
            language="powershell"
        )
        return

    clave = st.text_input("Contraseña administrativa", type="password")
    if clave != clave_configurada:
        st.warning("Ingresa la contraseña administrativa para continuar.")
        return

    st.success("Acceso administrativo habilitado.")
    registros = listar_citas()
    df = pd.DataFrame(registros)

    if df.empty:
        st.info("Todavía no hay citas registradas.")
        return

    a, b, c = st.columns(3)
    a.metric("Citas registradas", len(df))
    b.metric("Pendientes", int((df["estatus"] == "Pendiente").sum()))
    c.metric("Por revisar vehículo", int((df["tipo_vehiculo"] == "Por revisar").sum()))

    st.subheader("Bitácora de visitas")
    st.dataframe(
        df[["folio", "fecha_cita", "hora_cita", "nombre_cliente", "telefono",
            "fraccionamiento", "tipo_vehiculo", "vendedor", "estatus", "acceso"]],
        use_container_width=True, hide_index=True
    )

    st.subheader("Consultar y actualizar una cita")
    folio = st.selectbox("Selecciona folio", df["folio"].tolist())
    registro = next(r for r in registros if r["folio"] == folio)

    ruta = ROOT / registro["imagen_vehiculo"]
    if ruta.exists():
        st.image(str(ruta), caption=f"Vehículo registrado: {registro['tipo_vehiculo']}", width=420)

    with st.form("actualizar_cita"):
        vendedor = st.text_input("Vendedor asignado", value=registro.get("vendedor") or "")
        estatus = st.selectbox(
            "Estatus", ["Pendiente", "Confirmada", "Atendida", "Cancelada"],
            index=["Pendiente", "Confirmada", "Atendida", "Cancelada"].index(registro["estatus"])
        )
        acceso = st.selectbox(
            "Control de acceso", ["Pendiente", "Autorizado", "Ingresó", "Rechazado"],
            index=["Pendiente", "Autorizado", "Ingresó", "Rechazado"].index(registro["acceso"])
        )
        tipo = st.selectbox(
            "Tipo de vehículo (confirmación administrativa)",
            ["Por revisar", "automovil", "camioneta", "motocicleta"],
            index=["Por revisar", "automovil", "camioneta", "motocicleta"].index(
                registro["tipo_vehiculo"] if registro["tipo_vehiculo"] in
                ["Por revisar", "automovil", "camioneta", "motocicleta"] else "Por revisar"
            )
        )
        guardar = st.form_submit_button("Guardar cambios")
    if guardar:
        actualizar_cita(folio, vendedor, estatus, acceso, tipo)
        st.success("Cita actualizada.")
        st.rerun()

    st.subheader("Exportar bitácora")
    ruta_xlsx = exportar_bitacora()
    st.download_button(
        "Descargar bitacora_citas.xlsx",
        data=ruta_xlsx.read_bytes(),
        file_name="bitacora_citas.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

st.sidebar.title("ELTER")
seccion = st.sidebar.radio(
    "Menú principal",
    [
        "Chat con Elter",
        "Administración",
        "Evaluación"
    ]
)
if seccion == "Chat con Elter":
    mostrar_chat()

elif seccion == "Administración":
    if not verificar_acceso():
        st.stop()
    else:
        st.title("Panel administrativo")
        
        panel_administrativo()

    if st.sidebar.button("Cerrar sesión"):
        cerrar_sesion()

        

elif seccion == "Evaluación":
    mostrar_evaluacion()

