import joblib
from groq import Groq
import pandas as pd
import streamlit as st


# Configuración de la página
st.set_page_config(
    page_title="Mantenimiento Predictivo",
    page_icon="⚙️",
    layout="centered",
)

# Cargar el modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


modelo = cargar_modelo()

# Interfaz
st.title("⚙️ Sistema de Mantenimiento Predictivo")
st.write(
    "Ingresa las lecturas de los sensores para estimar el estado de la máquina."
)

st.subheader("Lecturas de sensores")

temperatura = st.number_input(
    "Temperatura (°C)",
    min_value=0.0,
    max_value=200.0,
    value=65.0,
    step=0.5,
)

vibracion = st.number_input(
    "Vibración (mm/s)",
    min_value=0.0,
    max_value=20.0,
    value=2.0,
    step=0.1,
)

horas = st.number_input(
    "Horas de operación",
    min_value=0,
    max_value=100000,
    value=500,
    step=50,
)

presion = st.number_input(
    "Presión (psi)",
    min_value=0.0,
    max_value=300.0,
    value=95.0,
    step=0.5,
)

if st.button("Analizar máquina"):
    # Mantener los nombres y el orden de las columnas usados al entrenar
    datos = pd.DataFrame(
        [[temperatura, vibracion, horas, presion]],
        columns=[
            "temperatura_c",
            "vibracion_mms",
            "horas_operacion",
            "presion_psi",
        ],
    )

    estado = int(modelo.predict(datos)[0])

    nombres_estados = {
        0: "Operación Normal",
        1: "Mantenimiento Preventivo",
        2: "Fallo Crítico",
    }

    nombre = nombres_estados.get(estado, "Estado desconocido")

    st.subheader("🛠️ Orden de trabajo sugerida")

    try:
        cliente = Groq(api_key=st.secrets["GROQ_API_KEY"])

        prompt = f"""
        Actúa como asistente de mantenimiento industrial.
        Redacta una orden de trabajo breve y clara usando estos datos:

        Temperatura: {temperatura} °C
        Vibración: {vibracion} mm/s
        Horas de operación: {horas}
        Presión: {presion} psi
        Estado predicho por el modelo: {nombre}

        Incluye:
        1. Diagnóstico.
        2. Prioridad (baja, media o alta).
        3. Acciones recomendadas para el personal técnico.
        4. Una nota de seguridad apropiada.

        No inventes mediciones ni afirmes que inspeccionaste físicamente la máquina.
        """

        respuesta = cliente.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente que redacta órdenes de trabajo "
                        "de mantenimiento industrial de forma clara y prudente."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=600,
        )

        st.markdown(respuesta.choices[0].message.content)

    except KeyError:
        st.error(
            "No se encontró GROQ_API_KEY. Revisa el archivo "
            ".streamlit/secrets.toml."
        )
    except Exception as error:
        st.error(f"No se pudo generar la orden de trabajo: {error}")

    st.subheader("Resultado de la predicción")

    if estado == 0:
        st.success(f"Estado detectado: **{nombre}**")
    elif estado == 1:
        st.warning(f"Estado detectado: **{nombre}**")
    else:
        st.error(f"Estado detectado: **{nombre}**")

    # Mostrar probabilidades estimadas por el clasificador
    probabilidades = modelo.predict_proba(datos)[0]
    st.write("Probabilidades estimadas por estado:")

    for clase, probabilidad in zip(modelo.classes_, probabilidades):
        etiqueta = nombres_estados.get(int(clase), f"Estado {clase}")
        st.write(f"- {etiqueta}: {probabilidad:.1%}")