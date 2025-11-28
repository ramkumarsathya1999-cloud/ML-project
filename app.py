import streamlit as st
import pandas as pd
import joblib

st.title("Tip Prediction App")

model = joblib.load("model.pkl")

total_bill = st.number_input("Total Bill Amount", min_value=0.0, value=20.0)
sex = st.selectbox("Gender", ["Male", "Female"])
smoker = st.selectbox("Smoker?", ["Yes", "No"])
day = st.selectbox("Day", ["Thur", "Fri", "Sat", "Sun"])
time = st.selectbox("Time", ["Lunch", "Dinner"])
size = st.number_input("Group Size", min_value=1, value=2)

input_data = pd.DataFrame([{
    "total_bill": total_bill,
    "sex": sex.lower(),
    "smoker": smoker.lower(),
    "day": day,
    "time": time.lower(),
    "size": size
}])

if st.button("Predict Tip"):
    tip = model.predict(input_data)[0]
    st.success(f"Estimated Tip: ${tip:.2f}")