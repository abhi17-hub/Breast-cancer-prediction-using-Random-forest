import streamlit as st
import pickle
import numpy as np

# Load model
with open("random_forest.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Breast Cancer Prediction App")
st.write("Enter the patient details below")

# Input features
mean_radius = st.number_input("Mean Radius")
mean_texture = st.number_input("Mean Texture")
mean_perimeter = st.number_input("Mean Perimeter")
mean_area = st.number_input("Mean Area")
mean_smoothness = st.number_input("Mean Smoothness")

# Remaining 25 features set to zero
features = [
    mean_radius,
    mean_texture,
    mean_perimeter,
    mean_area,
    mean_smoothness
]

# Add remaining features as zeros
while len(features) < 30:
    features.append(0)

# Prediction button
if st.button("Predict"):
    prediction = model.predict([features])

    if prediction[0] == 1:
        st.success("Benign (Non-Cancerous)")
    else:
        st.error("Malignant (Cancerous)")