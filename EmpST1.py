import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model with error handling
@st.cache_resource
def load_model():
    try:
        with open('attrition_rf_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("❌ **attrition_rf_model.pkl not found!** Run pickling code in notebook first.")
        st.stop()

model_data = load_model()
rf = model_data['rf']
features = model_data['features']

st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
st.title("🧑💼 Employee Attrition Predictor")
st.markdown("**Real Time Attrition Predictions**")
st.markdown("---")

st.sidebar.markdown("### 📊 Model Features")
st.sidebar.info(features)

# Create input form
st.header("👤 Enter Employee Details")
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Employee Details")
    overtime = st.selectbox("OverTime", ["No", "Yes"])
    hourly_rate = st.number_input("Hourly Rate", min_value=30.0, max_value=100.0, value=65.0, step=1.0)
    relationship_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
    performance_rating = st.slider("Performance Rating (1-4)", 1, 4, 3)
    years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 0)
    over18 = st.selectbox("Over18", ["Yes", "No"])
    job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3)
    num_companies_worked = st.number_input("Num Companies Worked", min_value=0, max_value=9, value=2)
    work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)
    job_level = st.slider("Job Level (1-5)", 1, 5, 2)
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Frequently", "Travel_Rarely"])

with col2:
    st.subheader("🎓 Education Details")
    education_field = st.selectbox("Education Field", 
                                  ["Life Sciences", "Medical", "Marketing", 
                                   "Technical Degree", "Human Resources", "Other"])

# Prediction button
if st.button("🚀 **Predict Attrition**", type="primary", use_container_width=True):
    
    # Fixed input_data dictionary
    input_data = {
        'OverTime': 1 if overtime == "Yes" else 0,
        'HourlyRate': hourly_rate,
        'RelationshipSatisfaction': relationship_satisfaction,
        'PerformanceRating': performance_rating,
        'Over18': 1 if over18 == "Yes" else 0,
        'JobInvolvement': job_involvement,
        'NumCompaniesWorked': num_companies_worked,
        'WorkLifeBalance': work_life_balance,
        'YearsSinceLastPromotion': years_since_last_promotion,
        'JobLevel': job_level
    }
    
    # One-hot encoding
    input_data['BusinessTravel_Non-Travel'] = 1 if business_travel == "Non-Travel" else 0
    input_data['BusinessTravel_Travel_Frequently'] = 1 if business_travel == "Travel_Frequently" else 0
    input_data['BusinessTravel_Travel_Rarely'] = 1 if business_travel == "Travel_Rarely" else 0
    
    input_data['EducationField_Human Resources'] = 1 if education_field == "Human Resources" else 0
    input_data['EducationField_Life Sciences'] = 1 if education_field == "Life Sciences" else 0
    input_data['EducationField_Marketing'] = 1 if education_field == "Marketing" else 0
    input_data['EducationField_Medical'] = 1 if education_field == "Medical" else 0
    input_data['EducationField_Other'] = 1 if education_field == "Other" else 0
    input_data['EducationField_Technical Degree'] = 1 if education_field == "Technical Degree" else 0
    
    # Create DataFrame and match columns
    single_df = pd.DataFrame([input_data])
    single_df = single_df.reindex(columns=features, fill_value=0)
    
    # Predict
    prediction = rf.predict(single_df)[0]
    prob_yes = rf.predict_proba(single_df)[0, 1]
    
    # Results
    st.markdown("---")
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        st.markdown("### 📊 **Prediction**")
        if prediction == 1:
            st.error("❌ **HIGH RISK** - Employee WILL LEAVE")
        else:
            st.success("✅ **LOW RISK** - Employee WILL STAY")
    
    with col2:
        st.metric("Probability of Leaving", f"{prob_yes:.1%}")
    
    with col3:
        risk_level = "🔴 HIGH" if prob_yes > 0.5 else "🟢 LOW"
        st.metric("Risk Level", risk_level)

st.markdown("---")
st.caption("✅ Model loaded successfully | Features matched!")
