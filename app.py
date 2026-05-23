import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

model = YOLO("best.pt")

st.title("Vehicle Detection System")

st.write("Upload an image to detect vehicles")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    image_np = np.array(image)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Detect Vehicles"):

        results = model.predict(
            image_np,
            conf=0.25
        )

        annotated_image = results[0].plot()

        annotated_image = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            annotated_image,
            caption="Detection Result",
            use_container_width=True
        )

        st.subheader("Detected Vehicles")

        boxes = results[0].boxes
        names = model.names

        detected = []

        for box in boxes:

            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            vehicle_name = names[cls_id]

            detected.append(
                f"{vehicle_name} : {conf:.2f}"
            )

        detected = list(set(detected))

        
        for item in detected:
            st.write(item)

        if len(detected) == 0:
            st.write("No vehicles detected")