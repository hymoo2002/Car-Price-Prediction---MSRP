
import joblib
import numpy as np
import pandas as pd
import streamlit as st

model = joblib.load("car_price_model.joblib")

st.title("Car Price Predictor")

make = st.text_input("Make", "BMW")
year = st.number_input("Year", 1990, 2017, 2015)
fuel = st.selectbox("Engine Fuel Type", ["regular unleaded", "premium unleaded (required)",
                                         "premium unleaded (recommended)", "diesel", "electric"])
hp = st.number_input("Engine HP", 50, 1200, 250)
cyl = st.number_input("Engine Cylinders", 0, 16, 6)
trans = st.selectbox("Transmission Type", ["AUTOMATIC", "MANUAL", "AUTOMATED_MANUAL", "DIRECT_DRIVE"])
wheels = st.selectbox("Driven_Wheels", ["front wheel drive", "rear wheel drive",
                                        "all wheel drive", "four wheel drive"])
doors = st.number_input("Number of Doors", 2, 4, 4)
size = st.selectbox("Vehicle Size", ["Compact", "Midsize", "Large"])
style = st.text_input("Vehicle Style", "Sedan")
hwy = st.number_input("highway MPG", 5, 120, 30)
city = st.number_input("city mpg", 5, 120, 22)
pop = st.number_input("Popularity", 0, 6000, 1500)

if st.button("Predict price"):
    row = pd.DataFrame([{
        "Make": make, "Year": year, "Engine Fuel Type": fuel, "Engine HP": hp,
        "Engine Cylinders": cyl, "Transmission Type": trans, "Driven_Wheels": wheels,
        "Number of Doors": doors, "Vehicle Size": size, "Vehicle Style": style,
        "highway MPG": hwy, "city mpg": city, "Popularity": pop,
    }])
    # Same feature engineering as in training
    row["HP_per_Cylinder"] = row["Engine HP"] / row["Engine Cylinders"].replace(0, np.nan)
    row["Avg_MPG"] = (row["highway MPG"] + row["city mpg"]) / 2
    row["Car_Age"] = 2017 - row["Year"]

    price = model.predict(row)[0]
    st.success(f"Estimated MSRP: ${price:,.0f}")
