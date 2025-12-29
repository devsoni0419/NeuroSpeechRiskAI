import streamlit as st
import tempfile

from src.inference import predict_from_audio


st.set_page_config(page_title="NeuroSpeech Risk AI")

st.title("AI-based Neurological Risk Screening (Speech)")
st.warning("⚠️ This tool estimates risk only. It is NOT a medical diagnosis.")

audio = st.file_uploader("Upload WAV audio", type=["wav"])

if audio:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(audio.read())
        risk = predict_from_audio(tmp.name)

    st.success(f"Estimated Neurological Risk Score: {risk}/100")
