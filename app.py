import streamlit as st
from modules.data_loader import load_data
from modules.model_trainer import train_neural_network
from modules.visualizer import show_accuracy
from modules.utils import log_message, handle_error, format_accuracy

st.set_page_config(page_title="Neural Network Classifier", layout="centered")

st.title("Neural Network Classification App")
st.write("Upload a dataset and train a neural network for classification.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = load_data(uploaded_file)
        log_message("Dataset loaded.")
        st.write("Preview of data:", df.head())
        
        target = st.selectbox("Select target column", df.columns, 
                              index=df.columns.get_loc("Admit_Chance") if "Admit_Chance" in df.columns else 0)
        epochs = st.slider("Number of epochs", 5, 100, 10)
        
        if st.button("Train Model"):
            log_message("Training Neural Network.")
            model, accuracy = train_neural_network(df, target, input_dim=df.drop(target, axis=1).shape[1], epochs=epochs)
            st.write("Model training complete.")
            st.metric("Test Accuracy", format_accuracy(accuracy))
            st.success("Neural network trained successfully.")
    except Exception as e:
        handle_error(e)
