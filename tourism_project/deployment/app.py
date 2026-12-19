
import os
import json
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline
model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
model = joblib.load(model_path)

# Load the feature schema
schema_path = os.path.join(os.path.dirname(__file__), "schema.json")

with open(schema_path, "r") as file:
    schema = json.load(file)

# Application title and description
st.title("Tourism Package Prediction App")

st.write("""
This application predicts whether a customer is likely to purchase
a tourism package based on their demographic details and travel preferences.
Enter the customer details below to get a prediction.
""")

# Collect customer information
age = st.number_input(
    "Age", schema["Age"]["min"],
    schema["Age"]["max"], schema["Age"]["default"]
)

city_tier = st.selectbox("City Tier", schema["CityTier"])

occupation = st.selectbox("Occupation", schema["Occupation"])

gender = st.selectbox("Gender", schema["Gender"])

marital_status = st.selectbox("Marital Status", schema["MaritalStatus"])

designation = st.selectbox("Designation", schema["Designation"])

monthly_income = st.number_input(
    "Monthly Income", schema["MonthlyIncome"]["min"],
    schema["MonthlyIncome"]["max"], schema["MonthlyIncome"]["default"]
)

own_car = st.selectbox(
    "Owns a Car", schema["OwnCar"],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Collect travel information
number_of_person = st.number_input(
    "Number of Persons Visiting",
    schema["NumberOfPersonVisiting"]["min"],
    schema["NumberOfPersonVisiting"]["max"],
    schema["NumberOfPersonVisiting"]["default"]
)

number_of_children = st.number_input(
    "Number of Children Visiting",
    schema["NumberOfChildrenVisiting"]["min"],
    schema["NumberOfChildrenVisiting"]["max"],
    schema["NumberOfChildrenVisiting"]["default"]
)

preferred_property_star = st.number_input(
    "Preferred Property Star",
    schema["PreferredPropertyStar"]["min"],
    schema["PreferredPropertyStar"]["max"],
    schema["PreferredPropertyStar"]["default"]
)

number_of_trips = st.number_input(
    "Number of Trips",
    schema["NumberOfTrips"]["min"],
    schema["NumberOfTrips"]["max"],
    schema["NumberOfTrips"]["default"]
)

passport = st.selectbox(
    "Has a Passport", schema["Passport"],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Create input DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "CityTier": city_tier,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_of_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income
}])

# Predict tourism package purchase
if st.button("Predict Package Purchase"):

    if number_of_children >= number_of_person:
        st.error("Please include at least one adult in the travelling group.")

    else:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0, 1]

        result = (
            "Likely to Purchase"
            if prediction == 1
            else "Unlikely to Purchase"
        )

        st.subheader("Prediction Result:")
        st.success(f"The model predicts: **{result}**")
        st.write(f"Purchase Probability: **{probability:.2%}**")
