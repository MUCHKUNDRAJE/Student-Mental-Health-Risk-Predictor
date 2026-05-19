import streamlit as st
import numpy as np
import pickle
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.set_page_config(page_title="Student Depression Predictor", page_icon="🧠")

st.title("🧠 Student Mental Health — Depression Risk Predictor")
st.markdown("Fill in the details below to predict depression risk.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 18, 30, 20)
    year = st.selectbox("Year of Study", [1, 2, 3, 4])
    cgpa = st.selectbox("CGPA Range", {
        "0 - 1.99": 1,
        "2.00 - 2.49": 2,
        "2.50 - 2.99": 3,
        "3.00 - 3.49": 4,
        "3.50 - 4.00": 5
    }.keys())

with col2:
    marital_status = st.selectbox("Marital Status", ["No", "Yes"])
    anxiety = st.selectbox("Do you have Anxiety?", ["No", "Yes"])
    panic_attack = st.selectbox("Do you have Panic Attacks?", ["No", "Yes"])

# Encode inputs
gender_enc = 1 if gender == "Female" else 0
marital_enc = 1 if marital_status == "Yes" else 0
anxiety_enc = 1 if anxiety == "Yes" else 0
panic_enc = 1 if panic_attack == "Yes" else 0

cgpa_map = {"0 - 1.99": 1, "2.00 - 2.49": 2, "2.50 - 2.99": 3, "3.00 - 3.49": 4, "3.50 - 4.00": 5}
cgpa_enc = cgpa_map[cgpa]

# Engineered features
gender_marital = gender_enc * marital_enc
is_senior = 1 if year >= 3 else 0
academic_pressure = year * (6 - cgpa_enc)

# Predict button
if st.button("Predict Depression Risk"):
    input_data = np.array([[gender_enc, age, year, cgpa_enc, marital_enc,
                            anxiety_enc, panic_enc, gender_marital,
                            is_senior, academic_pressure]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.markdown("---")

    if prediction == 1:
        st.error(f"⚠️ High Depression Risk Detected")
        st.metric("Depression Probability", f"{probability[1]*100:.1f}%")
    else:
        st.success(f"✅ Low Depression Risk")
        st.metric("Depression Probability", f"{probability[1]*100:.1f}%")

    # Probability bar
    st.markdown("### Risk Breakdown")
    st.progress(float(probability[1]))
    col1, col2 = st.columns(2)
    col1.metric("No Depression", f"{probability[0]*100:.1f}%")
    col2.metric("Depression", f"{probability[1]*100:.1f}%")