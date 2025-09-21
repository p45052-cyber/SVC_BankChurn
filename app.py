import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model and scaler
try:
    svc_model = joblib.load('svc_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("Model and scaler loaded successfully!")
except FileNotFoundError:
    st.error("Error: Model or scaler file not found. Make sure 'svc_model.pkl' and 'scaler.pkl' are in the same directory.")
    st.stop()

# Define the order of columns used during training
# This is crucial for consistent preprocessing
training_columns = ['credit_score', 'age', 'tenure', 'balance', 'products_number',
                    'credit_card', 'active_member', 'estimated_salary',
                    'country_Germany', 'country_Spain', 'gender_Male']

# Function to preprocess input data
def preprocess_input(data, scaler, training_columns):
    """
    Preprocesses user input to match the format used during model training.

    Args:
        data (dict): A dictionary containing the customer features.
        scaler (StandardScaler): The fitted StandardScaler object.
        training_columns (list): A list of column names in the order used during training.

    Returns:
        pd.DataFrame: The preprocessed data as a DataFrame.
    """
    input_df = pd.DataFrame([data])

    # Define the columns to be scaled and categorical columns
    original_cols = ['credit_score', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary']
    categorical_cols = ['country', 'gender']

    # Separate numerical and categorical columns
    input_numerical = input_df[original_cols]
    input_categorical = input_df[categorical_cols]


    # Scale the numerical features
    input_scaled_numerical = scaler.transform(input_numerical)

    # Convert scaled numerical array back to DataFrame with original column names
    input_scaled_numerical_df = pd.DataFrame(input_scaled_numerical, columns=original_cols, index=input_df.index)

    # Apply one-hot encoding to categorical features
    input_categorical_encoded = pd.get_dummies(input_categorical, columns=categorical_cols, drop_first=True)

    # Concatenate scaled numerical and encoded categorical features
    input_processed = pd.concat([input_scaled_numerical_df, input_categorical_encoded], axis=1)

    # Reindex the input data to match the training columns and fill missing columns with 0
    input_processed = input_processed.reindex(columns=training_columns, fill_value=0)

    return input_processed

# Streamlit App Title
st.title('Bank Customer Churn Prediction')

# Input fields for customer details
st.header('Enter Customer Details:')

credit_score = st.slider('Credit Score', 350, 850, 650)
country = st.selectbox('Country', ['France', 'Germany', 'Spain'])
gender = st.selectbox('Gender', ['Female', 'Male'])
age = st.slider('Age', 18, 92, 38)
tenure = st.slider('Tenure (Years)', 0, 10, 5)
balance = st.number_input('Balance', value=0.00, format="%.2f")
products_number = st.slider('Number of Products', 1, 4, 1)
credit_card = st.selectbox('Has Credit Card?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
active_member = st.selectbox('Is Active Member?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input('Estimated Salary', value=0.00, format="%.2f")

# Create a dictionary with the input data
input_data = {
    'credit_score': credit_score,
    'country': country,
    'gender': gender,
    'age': age,
    'tenure': tenure,
    'balance': balance,
    'products_number': products_number,
    'credit_card': credit_card,
    'active_member': active_member,
    'estimated_salary': estimated_salary
}

# Predict button
if st.button('Predict Churn'):
    # Preprocess the input data
    processed_input = preprocess_input(input_data, scaler, training_columns)

    # Make prediction
    prediction = svc_model.predict(processed_input)

    # Display the prediction
    st.header('Prediction Result:')
    if prediction[0] == 1:
        st.error('The customer is likely to churn.')
    else:
        st.success('The customer is likely to stay.')

    # Note: SVC does not directly provide probabilities unless probability=True was set during training.
    # If you need probabilities, consider using a model that supports it (e.g., Logistic Regression, RandomForest).
    # If probability=True was set, you could use svc_model.predict_proba(processed_input)
    # st.write("Prediction Probability (for class 1 - Churn):", svc_model.predict_proba(processed_input)[0][1])
