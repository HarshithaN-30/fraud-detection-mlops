import pandas as pd
import streamlit as st
import os

st.title("Fraud Detection Monitoring")

if os.path.exists("predictions_log.csv"):
    df = pd.read_csv("predictions_log.csv")
    st.write("Recent Predictions", df.tail(10))
    fraud_rate = (df["prediction"].sum() / len(df)) * 100
    st.metric("Fraud Rate (%)", f"{fraud_rate:.2f}")
else:
    st.write("⚠️ No predictions logged yet.")
