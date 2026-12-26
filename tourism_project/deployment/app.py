
import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "tourist_proj_model_v1.joblib")
model = joblib.load(model_path)

st.title("Visit with Us App")
st.write("""
This application predicts the likelihood of a customer to opt a wellness package.
Enter the data below to get a prediction.
""")

Age         = st.number_input("Age", 18, 100, 30)
DurationOfPitch = st.number_input("DurationOfPitch", 1, 100, 10)
NumberOfPersonVisiting = st.number_input("NumberOfPersonVisiting", 1, 10, 1)
NumberOfFollowups = st.number_input("NumberOfFollowups", 1, 10, 1)
NumberOfTrips = st.number_input("NumberOfTrips", 1, 10, 1)
NumberOfChildrenVisiting = st.number_input("NumberOfChildrenVisiting", 0, 10, 0)
MonthlyIncome = st.number_input("MonthlyIncome", 1000, 100000, 5000)
TypeofContact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", ["1", "2", "3"])
Occupation = st.selectbox("Occupation", ["Free Lancer", "Salaried", "Small Business", "Large Business"])
Gender = st.selectbox("Gender", ["Male", "Female"])
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "King", "Deluxe", "Super Deluxe"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", ["3", "4", "5"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
Passport = st.selectbox("Passport", ["1", "0"])
PitchSatisfactionScore = st.selectbox("Pitch Satisfaction Score", ["1", "2", "3", "4", "5"])
OwnCar = st.selectbox("Own Car", ["1", "0"])
Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

input_data = pd.DataFrame([{
    "Age": Age,
    "DurationOfPitch": DurationOfPitch,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "NumberOfTrips": NumberOfTrips,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "MonthlyIncome": MonthlyIncome,
    "TypeofContact": TypeofContact,
    "CityTier": CityTier,
    "Occupation": Occupation,
    "Gender": Gender,
    "ProductPitched": ProductPitched,
    "PreferredPropertyStar": PreferredPropertyStar,
    "MaritalStatus": MaritalStatus,
    "Passport": Passport,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "OwnCar": OwnCar,
    "Designation": Designation
}])

if st.button("Predict Tour Package"):
    prediction = model.predict(input_data)[0]
    result = "Likely to book " if prediction == 1 else "Unlikely to book"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
