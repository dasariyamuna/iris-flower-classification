import streamlit as st
import joblib

# Load the trained machine learning model
model = joblib.load("iris_model.pkl")

# Iris species names
species_names = ["Setosa", "Versicolor", "Virginica"]

# Application title
st.title("Iris Flower Classification")
st.write("Predict the species of an Iris flower using Machine Learning.")

st.subheader("Enter Flower Measurements")

# Input measurements
sepal_length = st.number_input(
    "Sepal Length (cm)", 0.0, 10.0, 5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", 0.0, 10.0, 3.5
)

petal_length = st.number_input(
    "Petal Length (cm)", 0.0, 10.0, 1.4
)

petal_width = st.number_input(
    "Petal Width (cm)", 0.0, 10.0, 0.2
)

# Prediction button
if st.button("Predict Flower Species"):

    input_data = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(input_data)

    predicted_species = species_names[prediction[0]]

    st.success(f"Predicted Flower Species: {predicted_species}")
