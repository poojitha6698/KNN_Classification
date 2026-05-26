import streamlit as st
import pandas as pd
import joblib

from src.eda import (
    target_distribution,
    correlation_heatmap,
    histograms,
    boxplots,
    pairplot_visual,
    scatter_plot
)


# PAGE CONFIGURATION


st.set_page_config(
    page_title="KNN Iris Classification",
    layout="wide"
)


# LOAD DATASET


df = pd.read_csv('data/Iris.csv')

# Load Model
model = joblib.load('saved_models/knn_model.pkl')


# TITLE


st.title("Iris Flower Classification using KNN")

# DATASET INFORMATION


st.header("Dataset Information")

st.write("### Dataset Shape")
st.write(df.shape)

st.write("### Dataset Preview")
st.dataframe(df.head())

st.write("### Statistical Summary")
st.dataframe(df.describe())


# EDA SECTION


st.header("Exploratory Data Analysis")

target_distribution(df)

correlation_heatmap(df)

histograms(df)

boxplots(df)

pairplot_visual(df)

scatter_plot(df)

# PREDICTION SECTION


st.header("🔍 Predict Iris Species")

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.0
    )

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.0
    )

with col2:

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.0
    )

# Prediction Input
input_data = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

# Prediction
prediction = model.predict(input_data)

if st.button("Predict"):

    st.success(
        f" Predicted Species: {prediction[0]}"
    )