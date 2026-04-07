# Project Report

## Title

Smart AI Predictive Engine for Personalized Heart Disease Prevention

## Abstract

Heart disease is one of the leading causes of death worldwide. Early detection and preventive action can significantly reduce serious health outcomes. This project presents an AI-based predictive engine that analyzes patient health parameters and estimates the risk of heart disease. The system also generates personalized prevention recommendations based on individual risk factors. A machine learning model is trained on structured health data and deployed through an interactive Streamlit web application for easy use and demonstration.

## Problem Statement

Many people do not receive early warning about potential cardiovascular risk until symptoms become severe. Manual analysis can be time-consuming and may not scale well for large populations. There is a need for a smart, data-driven tool that can support early screening and encourage preventive care.

## Objectives

1. Build a predictive model for heart disease risk estimation.
2. Develop a personalized recommendation engine for prevention guidance.
3. Provide a simple and interactive interface for end users.
4. Demonstrate how AI can support healthcare awareness and decision support.

## System Modules

### 1. Data Processing Module

- Loads patient data from a CSV file.
- Validates the expected columns.
- Falls back to synthetic data in demo mode.

### 2. Prediction Module

- Uses logistic regression for binary classification.
- Splits data into training and testing sets.
- Evaluates performance using accuracy and ROC-AUC.

### 3. Recommendation Module

- Generates rule-based personalized suggestions.
- Considers blood pressure, cholesterol, blood sugar, age, and exercise-related symptoms.

### 4. User Interface Module

- Built using Streamlit.
- Allows a user to enter patient parameters and view results instantly.

## Methodology

1. Collect heart-related clinical data.
2. Clean and validate the dataset.
3. Train a machine learning classification model.
4. Predict disease risk from new patient input.
5. Generate prevention guidance based on important risk indicators.
6. Present results through a user-friendly dashboard.

## Input Parameters

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting ECG
- Maximum heart rate
- Exercise induced angina
- ST depression
- Slope
- Number of major vessels
- Thalassemia indicator

## Expected Output

- Predicted heart disease risk
- Probability score
- Risk level classification
- Personalized prevention recommendations

## Future Enhancements

- Add explainable AI visualizations such as SHAP
- Integrate real-time wearable health data
- Connect to hospital databases
- Support multi-disease prediction
- Deploy online with secure authentication

## Conclusion

The proposed system shows how AI and machine learning can be used to support the early detection of heart disease risk and encourage timely preventive action. It combines prediction with personalized guidance, making the project technically useful as well as socially relevant.

