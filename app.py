%%writefile app.py

import streamlit as st
import pandas as pd
import joblib

# Load the pre-trained model and scaler
try:
    loaded_model = joblib.load('hierarchical_model.pkl')
    loaded_scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    st.error("Error: 'hierarchical_model.pkl' or 'scaler.pkl' not found. Make sure they are in the same directory as app.py")
    st.stop()

st.title('Customer Segmentation Predictor')
st.write('Enter customer details to predict their segment.')

# Input features from the user
genre_options = {'Male': 1, 'Female': 0}
genre = st.selectbox('Genre', list(genre_options.keys()))
age = st.slider('Age', 18, 70, 30)
annual_income = st.slider('Annual Income (k$)', 15, 137, 60)
spending_score = st.slider('Spending Score (1-100)', 1, 99, 50)

if st.button('Predict Cluster'):
    # Convert genre to numerical value
    genre_numerical = genre_options[genre]

    # Create a DataFrame from user input
    # Ensure column order matches training data: Genre, Age, Annual Income (k$), Spending Score (1-100)
    new_data = pd.DataFrame([[genre_numerical, age, annual_income, spending_score]],
                            columns=['Genre', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)'])

    # Scale the new data using the loaded scaler
    new_data_scaled = loaded_scaler.transform(new_data)

    # Predict the cluster
    predicted_cluster = loaded_model.fit_predict(new_data_scaled)[0]

    st.success(f'The predicted customer segment is Cluster: {predicted_cluster}')
