
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Cancer Risk Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {font-size: 48px; font-weight: bold; color: #1f77b4; text-align: center;}
.sub-header {font-size: 24px; color: #555; text-align: center; margin-bottom: 30px;}
.prediction-box {padding: 20px; border-radius: 10px; margin: 20px 0;}
.high-risk {background-color: #ffcccc; border: 2px solid #ff0000;}
.medium-risk {background-color: #fff3cd; border: 2px solid: #ffc107;}
.low-risk {background-color: #d4edda; border: 2px solid #28a745;}
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_model_and_scaler():
    with open('saved_models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('saved_models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_model_and_scaler()
    model_loaded = True
except:
    model_loaded = False
    st.error("⚠️ Model files not found. Please ensure saved_models directory exists.")

# Header
st.markdown('<p class="main-header">🏥 Cancer Risk Prediction System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Cancer Level Classification</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📊 Model Information")
    st.info("""
    **Model**: Logistic Regression  
    **Accuracy**: 100%  
    **Features**: 23 patient attributes  
    **Classes**: Low, Medium, High
    """)
    
    st.header("🎯 How to Use")
    st.write("""
    1. Enter patient information
    2. Click 'Predict Risk Level'
    3. View prediction results
    """)

# Main content
if model_loaded:
    tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📁 Batch Prediction", "📈 Model Performance"])
    
    with tab1:
        st.header("Enter Patient Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("👤 Demographics")
            age = st.number_input("Age", min_value=1, max_value=120, value=40, help="Patient's age in years")
            gender = st.selectbox("Gender", options=[1, 2], format_func=lambda x: "Male" if x==1 else "Female")
            
        with col2:
            st.subheader("🌍 Environmental Factors")
            air_pollution = st.slider("Air Pollution Level", 1, 8, 4)
            dust_allergy = st.slider("Dust Allergy", 1, 8, 4)
            occupational = st.slider("Occupational Hazards", 1, 8, 4)
            
        with col3:
            st.subheader("🧬 Health History")
            genetic_risk = st.slider("Genetic Risk", 1, 7, 3)
            chronic_lung = st.slider("Chronic Lung Disease", 1, 7, 3)
            balanced_diet = st.slider("Balanced Diet", 1, 7, 4)
        
        col4, col5, col6 = st.columns(3)
        
        with col4:
            st.subheader("🚬 Lifestyle")
            alcohol = st.slider("Alcohol Use", 1, 8, 4)
            smoking = st.slider("Smoking", 1, 8, 4)
            obesity = st.slider("Obesity Level", 1, 8, 4)
            passive_smoker = st.slider("Passive Smoker", 1, 8, 4)
            
        with col5:
            st.subheader("😷 Symptoms (Part 1)")
            chest_pain = st.slider("Chest Pain", 1, 8, 4)
            coughing_blood = st.slider("Coughing of Blood", 1, 8, 4)
            fatigue = st.slider("Fatigue", 1, 8, 4)
            weight_loss = st.slider("Weight Loss", 1, 8, 4)
            
        with col6:
            st.subheader("😷 Symptoms (Part 2)")
            shortness_breath = st.slider("Shortness of Breath", 1, 8, 4)
            wheezing = st.slider("Wheezing", 1, 8, 4)
            swallowing_diff = st.slider("Swallowing Difficulty", 1, 8, 4)
            clubbing_nails = st.slider("Clubbing of Finger Nails", 1, 8, 4)
            
        col7, col8, col9 = st.columns(3)
        with col7:
            frequent_cold = st.slider("Frequent Cold", 1, 8, 4)
        with col8:
            dry_cough = st.slider("Dry Cough", 1, 8, 4)
        with col9:
            snoring = st.slider("Snoring", 1, 8, 4)
        
        st.markdown("---")
        
        if st.button("🔮 Predict Cancer Risk Level", type="primary", use_container_width=True):
            # Create input array
            input_data = np.array([[
                age, gender, air_pollution, alcohol, dust_allergy, occupational,
                genetic_risk, chronic_lung, balanced_diet, obesity, smoking,
                passive_smoker, chest_pain, coughing_blood, fatigue, weight_loss,
                shortness_breath, wheezing, swallowing_diff, clubbing_nails,
                frequent_cold, dry_cough, snoring
            ]])
            
            # Scale and predict
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            prediction_proba = model.predict_proba(input_scaled)[0]
            
            # Display result
            st.markdown("## 🎯 Prediction Results")
            
            if prediction == "High":
                risk_class = "high-risk"
                icon = "🔴"
            elif prediction == "Medium":
                risk_class = "medium-risk"
                icon = "🟡"
            else:
                risk_class = "low-risk"
                icon = "🟢"
            
            st.markdown(f"""
            <div class="prediction-box {risk_class}">
                <h2 style="text-align: center;">{icon} Predicted Risk Level: {prediction}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Show probabilities
            st.subheader("📊 Confidence Scores")
            prob_df = pd.DataFrame({
                'Risk Level': model.classes_,
                'Probability (%)': [f"{p*100:.2f}%" for p in prediction_proba]
            })
            st.dataframe(prob_df, use_container_width=True)
            
            # Recommendations
            st.subheader("💡 Recommendations")
            if prediction == "High":
                st.error("""
                - 🏥 Immediate medical consultation recommended
                - 🔬 Consider comprehensive screening
                - 👨‍⚕️ Consult an oncologist
                """)
            elif prediction == "Medium":
                st.warning("""
                - 📅 Schedule regular check-ups
                - 🏃 Adopt healthier lifestyle
                - 📊 Monitor symptoms closely
                """)
            else:
                st.success("""
                - ✅ Maintain healthy lifestyle
                - 🏃 Regular exercise recommended
                - 🥗 Continue balanced diet
                """)
    
    with tab2:
        st.header("📁 Batch Prediction (Upload CSV)")
        st.info("Upload a CSV file with patient data for bulk predictions")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:")
                st.dataframe(batch_df.head())
                
                if st.button("Process Batch Predictions"):
                    # Assume CSV has same 23 features
                    if batch_df.shape[1] >= 23:
                        feature_cols = batch_df.columns[1:24]  # Skip Patient ID
                        X_batch = batch_df[feature_cols]
                        X_batch_scaled = scaler.transform(X_batch)
                        predictions = model.predict(X_batch_scaled)
                        
                        batch_df['Predicted_Risk'] = predictions
                        st.success("✅ Predictions completed!")
                        st.dataframe(batch_df)
                        
                        # Download results
                        csv = batch_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                    else:
                        st.error("❌ CSV must have at least 23 feature columns")
            except Exception as e:
                st.error(f"Error processing file: {e}")
    
    with tab3:
        st.header("📈 Model Performance Metrics")
        
        try:
            with open('saved_models/results_comparison.pkl', 'rb') as f:
                results_df = pickle.load(f)
            
            st.subheader("🏆 All Models Comparison")
            st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))
            
            st.subheader("📊 Accuracy Comparison")
            st.bar_chart(results_df['Accuracy'])
            
        except:
            st.info("Model comparison data not available")
else:
    st.error("⚠️ Please ensure model files are in the 'saved_models' directory")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>  
<p>🏥 Cancer Risk Prediction System | Powered by Machine Learning</p>
<p>⚠️ This is an AI prediction tool. Always consult healthcare professionals for medical advice.</p>
</div>
""", unsafe_allow_html=True)
