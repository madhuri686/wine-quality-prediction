import streamlit as st
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import base64

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# ---------------- BACKGROUND IMAGE ----------------
def set_bg(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Add your wine background image (jpg/png)
# Example: wine_bg.jpg


# ---------------- LOAD MODEL & SCALER ----------------
model = pickle.load(open("finalized_model.sav", "rb"))
scaler = pickle.load(open("scaler_model.sav", "rb"))

# ---------------- LOAD DATASET ----------------
df = pd.read_csv("winequality-red.csv")

avg_quality = round(df["quality"].mean(), 2)
min_quality = df["quality"].min()

# ---------------- TITLE ----------------
st.markdown(
    "<h1 style='text-align:center; color:white;'>🍷 Wine Quality Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:white;'>Predict wine quality using machine learning</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("🍇 Wine Features")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 8.5)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.5, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar", 0.5, 15.0, 2.5)
chlorides = st.sidebar.slider("Chlorides", 0.01, 0.6, 0.09)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1, 80, 15)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 6, 300, 46)
density = st.sidebar.slider("Density", 0.990, 1.005, 0.996)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.3)
sulphates = st.sidebar.slider("Sulphates", 0.3, 2.0, 0.65)
alcohol = st.sidebar.slider("Alcohol", 8.0, 15.0, 10.0)

# ---------------- INPUT DATAFRAME ----------------
input_data = pd.DataFrame([[
    fixed_acidity, volatile_acidity, citric_acid,
    np.log(residual_sugar),
    np.log(chlorides),
    np.log(free_sulfur_dioxide + 1),
    np.log(total_sulfur_dioxide + 1),
    density, pH,
    np.log(sulphates),
    alcohol
]], columns=[
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
    'density', 'pH', 'sulphates', 'alcohol'
])

# ---------------- SCALING ----------------
input_scaled = scaler.transform(input_data)

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Wine Quality"):
    prediction = model.predict(input_scaled)[0]

    st.success(f"🍷 **Predicted Wine Quality: {prediction}**")

    if prediction >= 7:
        st.markdown("⭐ **Excellent Quality Wine**")
    elif prediction >= 5:
        st.markdown("⭐ **Average Quality Wine**")
    else:
        st.markdown("⚠️ **Low Quality Wine**")

# ---------------- STATISTICS SECTION ----------------
st.markdown("---")
st.subheader("📊 Wine Quality Statistics")

col1, col2 = st.columns(2)

with col1:
    st.metric("⭐ Average Wine Quality", avg_quality)

with col2:
    st.metric("⚠️ Least Wine Quality", min_quality)

st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:white;'>Developed using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)
