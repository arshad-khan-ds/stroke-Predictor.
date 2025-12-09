
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Loading the trained model, scaler, and feature columns
try:
    model = joblib.load('logistic_regression_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
except FileNotFoundError:
    st.error("Model, scaler, or feature columns file not found. Make sure 'logistic_regression_model.pkl', 'scaler.pkl', and 'feature_columns.pkl' are in the same directory.")
    st.stop()

st.title('Stroke Prediction App')
st.write('Enter patient details to predict the likelihood of stroke.')


# Collecting user input for each feature
gender = st.selectbox('Gender', ['Male', 'Female', 'Other'])
age = st.slider('Age', 0.08, 82.0, 45.0, step=0.1)
hypertension = st.selectbox('Hypertension', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
heart_disease = st.selectbox('Heart Disease', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
ever_married = st.selectbox('Ever Married', ['Yes', 'No'])
work_type = st.selectbox('Work Type', ['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'])
residence_type = st.selectbox('Residence Type', ['Urban', 'Rural'])
avg_glucose_level = st.slider('Average Glucose Level', 55.12, 271.74, 100.0, step=0.1)
bmi = st.slider('BMI', 10.3, 97.6, 28.89, step=0.1) # Using mean BMI as default
smoking_status = st.selectbox('Smoking Status', ['never smoked', 'formerly smoked', 'smokes', 'Unknown'])

# --- Preprocessing User Input ---

def preprocess_input(gender, age, hypertension, heart_disease, ever_married, work_type, residence_type, avg_glucose_level, bmi, smoking_status, feature_columns, scaler):
    # Creating a dictionary from inputs
    input_data = {
        'gender': gender,
        'age': age,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'ever_married': ever_married,
        'work_type': work_type,
        'Residence_type': residence_type,
        'avg_glucose_level': avg_glucose_level,
        'bmi': bmi,
        'smoking_status': smoking_status
    }
    
    # Converting to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # One-hot encode categorical features (using the same logic as training)
    # The original dataframe's object_cols were: 'gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'
    object_cols_streamlit = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    input_df_processed = pd.get_dummies(input_df, columns=object_cols_streamlit, drop_first=True)
    
    # Converting boolean columns (from get_dummies) to int
    for col in input_df_processed.select_dtypes(include='bool').columns:
        input_df_processed[col] = input_df_processed[col].astype(int)

   
    final_input = pd.DataFrame(columns=feature_columns)
    
    final_input = pd.concat([final_input, input_df_processed], ignore_index=True)
    final_input = final_input.fillna(0) 
    # Ensuring the order of columns matches the training data
    final_input = final_input[feature_columns]

    # Scaling the numerical features
    scaled_input = scaler.transform(final_input)
    
    return scaled_input

if st.button('Predict Stroke Risk'):
    processed_input = preprocess_input(gender, age, hypertension, heart_disease, ever_married, work_type, residence_type, avg_glucose_level, bmi, smoking_status, feature_columns, scaler)
    prediction = model.predict(processed_input)
    prediction_proba = model.predict_proba(processed_input)[:, 1]

    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f"High likelihood of stroke! Probability: {prediction_proba[0]:.2f}")
    else:
        st.success(f"Low likelihood of stroke. Probability: {prediction_proba[0]:.2f}")
    st.write("Note: This is a predictive model result and should not replace professional medical advice.")
