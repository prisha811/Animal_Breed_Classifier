import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("animal_breed_classifier.keras")

# Breed names
class_names = [
'Abyssinian', 'Bengal', 'Birman', 'Bombay',
'British_Shorthair', 'Egyptian_Mau',
'Maine_Coon', 'Persian', 'Ragdoll',
'Russian_Blue', 'Siamese', 'Sphynx',
'american_bulldog',
'american_pit_bull_terrier',
'basset_hound',
'beagle',
'boxer',
'chihuahua',
'english_cocker_spaniel',
'english_setter',
'german_shorthaired',
'great_pyrenees',
'havanese',
'japanese_chin',
'keeshond',
'leonberger',
'miniature_pinscher',
'newfoundland',
'pomeranian',
'pug',
'saint_bernard',
'samoyed',
'scottish_terrier',
'shiba_inu',
'staffordshire_bull_terrier',
'wheaten_terrier',
'yorkshire_terrier'
]

st.title("🐶🐱 Animal Breed Classifier")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, width=300)

    img = image.resize((224,224))
    img = np.array(img)/255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction)*100

    st.success(
        f"Breed: {class_names[predicted_class]}"
    )

    st.write(f"Confidence: {confidence:.2f}%")