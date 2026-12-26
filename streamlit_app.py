import json

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app import BASE, MODEL_FILES, predict

st.set_page_config(page_title="LandScope AI")
st.title("LandScope AI")
st.write("Unggah foto pemandangan untuk mengenali apakah itu bangunan, hutan, "
         "gletser, gunung, laut, atau jalan.")

file = st.file_uploader("Foto (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                        max_upload_size=5)
if file:
    try:
        image = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("File tidak bisa dibaca. Pilih gambar JPG atau PNG lain.")
        st.stop()
    st.image(image)
    for column, name in zip(st.columns(len(MODEL_FILES)), MODEL_FILES):
        with column:
            st.subheader(name)
            with st.spinner("Memproses..."):
                for label, p in predict(name, image):
                    st.progress(min(int(round(p)), 100), text=f"{label} {p:.1f}%")

metrics = BASE / "models" / "metrics.json"
if metrics.exists():
    st.subheader("Kinerja model pada data uji")
    st.table([{"Model": n, "Akurasi": f"{m['accuracy']:.3f}", "F1 (macro)": f"{m['f1']:.3f}"}
              for n, m in json.loads(metrics.read_text()).items()])
