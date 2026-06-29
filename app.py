import streamlit as st
import joblib
import numpy as np

# Load CSS
with open("app.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

model = joblib.load("random_forest_model.pkl")

st.title("🍔 Restaurant Rating Prediction")

features = []

columns = [
    "Food_Rating",
    "Service_Rating",
    "Smoker",
    "Drink_Level",
    "Transportation_Method",
    "Marital_Status",
    "Age",
    "Budget",
    "Alcohol_Service",
    "Smoking_Allowed",
    "Price",
    "Cuisine_Match"
]

for col in columns:
    value = st.number_input(col, value=0.0)
    features.append(value)

if st.button("Predict"):
    input_data = np.array([features])
    prediction = model.predict(input_data)
    st.success(f"⭐ Predicted Rating: {prediction[0]}")