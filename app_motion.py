import tempfile
import cv2
import numpy as np
import streamlit as st

st.title("11 — Penghitung Gerakan pada Video")
st.warning("Foreground motion, bukan pengenalan manusia. Gunakan video berizin.")

f = st.file_uploader("Video kamera statis", type=["mp4", "avi", "mov"])
area = st.slider("Area blob minimum", 100, 8000, 900, 100)

if f and st.button("Analisis"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(f.read())
        path = tmp.name

    cap = cv2.VideoCapture(path)
    sub = cv2.createBackgroundSubtractorMOG2()
    samples = []
    maxn = 0
    i = 0

    while i < 400:
        ok, fr = cap.read()
        if not ok:
            break
        m = cv2.threshold(sub.apply(fr), 220, 255, cv2.THRESH_BINARY)[1]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n = 0
        for c in cs:
            if cv2.contourArea(c) < area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(fr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            n += 1
        maxn = max(maxn, n)
        if i % 20 == 0:
            samples.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        i += 1

    cap.release()
    st.metric("Blob bergerak maksimum/frame", maxn)
    st.image(samples)
    st.caption("Blob bisa menggabungkan orang atau bayangan. Untuk people counting gunakan person detector + tracker.")