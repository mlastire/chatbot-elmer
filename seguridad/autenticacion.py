import streamlit as st
import hmac


def verificar_acceso():

    if "admin_autenticado" not in st.session_state:
        st.session_state.admin_autenticado = False

    if st.session_state.admin_autenticado:
        return True

    st.subheader("Acceso administrativo")

    with st.form("formulario_login"):

        password = st.text_input(
            "Contraseña",
            type="password"
        )

        ingresar = st.form_submit_button("Ingresar")

    if ingresar:

        try:
            password_correcto = st.secrets["ELTER_ADMIN_PASSWORD"]

        except (KeyError, FileNotFoundError):
            st.error("Contraseña administrativa no configurada.")
            return False

        if hmac.compare_digest(
            password.encode("utf-8"),
            password_correcto.encode("utf-8")
        ):

            st.session_state.admin_autenticado = True
            st.rerun()

        else:
            st.error("Contraseña incorrecta.")

    return False


def cerrar_sesion():

    st.session_state.admin_autenticado = False
    st.rerun()