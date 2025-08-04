import streamlit as st

def show_accuracy(accuracy):
    st.metric("Neural Network Accuracy", f"{accuracy*100:.2f}%")
