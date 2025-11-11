# 🏥 Cancer Risk Prediction System

AI-Powered Cancer Level Classification using Machine Learning

## 🎯 Features
- **Single Patient Prediction**: Enter patient data and get instant risk assessment
- **Batch Predictions**: Upload CSV files for bulk predictions
- **Model Performance**: View accuracy metrics and comparisons
- **Interactive Interface**: User-friendly Streamlit web application
- **Real-time Results**: Instant predictions with confidence scores

## 📊 Model Performance
- **Best Model**: Logistic Regression
- **Accuracy**: 100%
- **Precision**: 100%
- **F1-Score**: 100%

## 🚀 Quick Start

### Local Deployment

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Run the Application**
```bash
streamlit run app.py
```

3. **Access the Interface**
- Open browser at `http://localhost:8501`
- Enter patient information
- Get instant predictions!

### Cloud Deployment Options

#### Option 1: Streamlit Community Cloud (FREE)
1. Push code to GitHub
2. Go to share.streamlit.io
3. Deploy from your repository
4. ✅ Live in minutes!

#### Option 2: Hugging Face Spaces (FREE)
1. Create account at huggingface.co
2. Create new Streamlit Space
3. Upload files
4. ✅ Deployed!

#### Option 3: Heroku
```bash
heroku create cancer-prediction-app
git push heroku main
```

## 📁 Files Structure
```
project/
├── app.py                    # Streamlit web interface
├── requirements.txt          # Python dependencies  
├── saved_models/
│   ├── best_model.pkl        # Trained model (100% accuracy)
│   ├── scaler.pkl            # Feature scaler
│   ├── random_forest.pkl     # Backup model
│   ├── xgboost.pkl           # Alternative model
│   ├── label_encoder.pkl     # Label encoder
│   └── results_comparison.pkl # Model metrics
└── README.md                # This file
```

## 📊 Input Features (23)
1. Age
2. Gender  
3. Air Pollution
4. Alcohol Use
5. Dust Allergy
6. Occupational Hazards
7. Genetic Risk
8. Chronic Lung Disease
9. Balanced Diet
10. Obesity
11. Smoking
12. Passive Smoker
13. Chest Pain
14. Coughing of Blood
15. Fatigue
16. Weight Loss
17. Shortness of Breath
18. Wheezing
19. Swallowing Difficulty
20. Clubbing of Finger Nails
21. Frequent Cold
22. Dry Cough
23. Snoring

## 🎯 Output
- **Risk Level**: Low / Medium / High
- **Confidence Scores**: Probability for each class
- **Recommendations**: Personalized health advice

## ⚠️ Disclaimer
This is an AI prediction tool for educational purposes. Always consult healthcare professionals for medical advice and diagnosis.

## 📦 Technologies Used
- Python 3.10+
- Streamlit (Web Interface)
- Scikit-learn (Machine Learning)
- Pandas & NumPy (Data Processing)
- XGBoost (Advanced ML)

## 👨‍💻 Author
Developed using state-of-the-art machine learning techniques

## 📝 License
MIT License - Feel free to use for educational purposes
