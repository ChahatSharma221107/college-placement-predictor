import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Load your trained model smoothly
@st.cache_resource
def load_model():
    return joblib.load('classifier_model.pkl')

model = load_model()

# 2. Page Configuration & Title
st.set_page_config(page_title="Placement Predictor", page_icon="🎓", layout="centered")

st.title("🎓 College Placement Predictor AI")
st.write("This app uses your CGPA and IQ metrics to predict your campus placement probability based on historical training data.")
st.write("---")

# 3. Create Input Fields for the Two Features
st.subheader("Enter Student Details")

# Input for CGPA (Adjust min/max if your specific dataset used a 10-point scale instead of a 4-point scale)
cgpa = st.number_input(
    "Cumulative Grade Point Average (CGPA)", 
    min_value=0.0, 
    max_value=10.0, 
    value=7.5, 
    step=0.1,
    help="Enter your academic CGPA score."
)

# Input for IQ
iq = st.slider(
    "IQ Score", 
    min_value=70, 
    max_value=150, 
    value=100, 
    step=1,
    help="Typical average score is 100."
)

st.write("---")

# 4. Run Model Prediction
if st.button("🔮 Predict Placement Status", type="primary"):
    # Format the inputs into a 2D array: [[cgpa, iq]]
    # Ensure the order matches exactly how X_train was structured!
    input_features = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
    
    # Run prediction (0 or 1)
    prediction = model.predict(input_features)
    
    # Optional: Get probability if your classifier supports it (e.g., Logistic Regression or Random Forest)
    try:
        prediction_proba = model.predict_proba(input_features)[0][1] * 100
    except:
        prediction_proba = None

    # 5. Display the Results Beautifully
    st.subheader("Prediction Result:")
    
    if prediction[0] == 1:
        st.success("🎉 **Congratulations! The model predicts you WILL be placed!**")
        if prediction_proba is not None:
            st.info(f"Placement Probability: **{prediction_proba:.2f}%**")
    else:
        st.error("⚠️ **The model predicts a lower likelihood of placement right now.**")
        if prediction_proba is not None:
            st.info(f"Placement Probability: **{prediction_proba:.2f}%**")
            
        st.warning("💡 *Tip: Focus on boosting your core academic performance or project portfolio to push your odds up!*")