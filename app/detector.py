import streamlit as st
import joblib
import re
import unicodedata

st.set_page_config(page_title="Detector de Fraudes", layout="centered")
st.markdown("""<style>
.big {font-size:22px;} .alerta {background:#ffcccc; padding:20px; border-radius:10px;}
.seguro {background:#ccffcc; padding:20px; border-radius:10px;}
textarea {font-size:18px;} button {font-size:20px; padding:12px;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def cargar():
    return joblib.load("modelos/modelo_fraudes.pkl"), joblib.load("modelos/vectorizador.pkl")

modelo, vec = cargar()

def limpiar(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize('NFD', texto).encode('ascii', 'ignore').decode('utf-8')
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

st.title("🔍 Detector de Mensajes Fraudulentos")
mensaje = st.text_area("Escribe o pega el mensaje:", height=150)

if st.button("Analizar", type="primary"):
    if mensaje.strip():
        texto_limpio = limpiar(mensaje)
        vector = vec.transform([texto_limpio])
        pred = modelo.predict(vector)[0]
        prob = modelo.predict_proba(vector)[0][pred] * 100
        
        if pred == 1:
            st.markdown(f"<div class='alerta'><h3>⚠️ POSIBLEMENTE FRAUDULENTO</h3><p>Probabilidad: {prob:.1f}%</p><p>No compartas datos personales ni enlaces.</p></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='seguro'><h3>✅ PARECE SEGURO</h3><p>Probabilidad: {prob:.1f}%</p><p>Confirma siempre por canal oficial.</p></div>", unsafe_allow_html=True)
    else:
        st.warning("Ingresa un mensaje para analizar")

st.markdown("---")
st.markdown("*Proyecto de Grado - Bolivia*")