import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error

# Load CSV
df = pd.read_csv("ford.xls")

# FIX: Remove NaN values
df = df.dropna(subset=["mileage", "price"])

# Load Model
model = joblib.load("car_price_model.pkl")

# UI
st.title("Simple Linear Regression Model")
st.subheader("Car Price Prediction (Ford Dataset)")


mileage_input = st.number_input("Mileage:", min_value=0, step=1000)

if st.button("Predict Price"):
    pred = model.predict([[mileage_input]])[0]
    st.success(f"Predicted Price: ₹{pred:,.2f}")

# Metrics section SAFE now
Y = df["price"]
X = df[["mileage"]]
Y_pred = model.predict(X)

mse = mean_squared_error(Y, Y_pred)
st.write("MSE:", mse)
st.write("MSE ** 0.2:", mse ** 0.2)

if st.checkbox("Show Dataset"):
    st.dataframe(df.head())
# "C:\Program Files\Python311\python.exe" -m streamlit run app.py"
