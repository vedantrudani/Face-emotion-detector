import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import pandas as pd
from PIL import Image


st.set_page_config(page_title="AI Face Emotion Detector", layout="centered")
st.title("🧠 Face Emotion Detection System")
st.markdown("---")
st.write("Upload a clear facial portrait image below to view deep learning emotion analysis metrics.")


EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


@st.cache_resource
def load_emotion_model():
    try:
        return tf.keras.models.load_model('model.h5')
    except Exception as e:
        st.error(f"Could not load 'model.h5'. Ensure you ran 'generate_model.py' first! Details: {e}")
        return None

model = load_emotion_model()


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


uploaded_file = st.file_uploader("Select an image file (JPG, JPEG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file)
    frame = np.array(image)
    
    
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    display_frame = frame.copy()

    
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        st.warning("⚠️ No faces detected. Please make sure the face is well-lit and facing the camera directly.")
        st.image(image, caption="Uploaded Original Image", use_container_width=True)
    else:
        st.success(f"🎉 Successfully tracked {len(faces)} individual face(s)!")
        
        
        for (x, y, w, h) in faces:
           
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            
            roi_gray = gray_frame[y:y+h, x:x+w]
            
           
            roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
            roi_gray = roi_gray.astype("float32") / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=0)
            roi_gray = np.expand_dims(roi_gray, axis=-1)

            if model is not None:
                
                prediction = model.predict(roi_gray)
                max_index = int(np.argmax(prediction))
                predicted_emotion = EMOTION_LABELS[max_index]
                confidence = prediction[0][max_index] * 100

                
                label_text = f"{predicted_emotion} ({confidence:.1f}%)"
                cv2.putText(display_frame, label_text, (x, y - 12), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="Primary Expression", value=predicted_emotion)
                with col2:
                    st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
                
               
                st.write("### Emotion Distribution Breakdown")
                chart_data = pd.DataFrame({
                    'Emotion': EMOTION_LABELS,
                    'Confidence': prediction[0] * 100
                }).set_index('Emotion')
                st.bar_chart(chart_data)

        st.markdown("---")
        st.image(display_frame, caption="Processed Image Matrix Output", use_container_width=True)