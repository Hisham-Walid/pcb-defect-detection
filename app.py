"""Small Streamlit demo for a trained PCB defect detector."""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="PCB Defect Detection", page_icon="🔍", layout="wide")
st.title("AI-powered PCB defect detection")
st.caption("YOLO detector for six DeepPCB defect classes. Use only with a trained checkpoint.")

weights = st.sidebar.text_input("Checkpoint", "runs/train/yolo11n_deeppcb_gpu/weights/best.pt")
confidence = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
upload = st.file_uploader("Upload a PCB test image", type=("jpg", "jpeg", "png"))

if upload is not None:
    if not Path(weights).exists():
        st.error("Checkpoint not found. Train the model or select a valid best.pt file.")
        st.stop()
    data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        st.error("The uploaded file could not be decoded as an image.")
        st.stop()
    with st.spinner("Running detection…"):
        result = YOLO(weights).predict(image, conf=confidence, verbose=False)[0]
    original, detected = st.columns(2)
    original.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input", use_container_width=True
    )
    detected.image(
        cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB),
        caption="Detections",
        use_container_width=True,
    )
    rows = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            rows.append({"defect": result.names[class_id], "confidence": float(box.conf.item())})
    st.dataframe(rows, use_container_width=True)

