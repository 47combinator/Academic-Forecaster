# Academic Performance Forecasting & Risk Analytics System

An advanced, AI-powered academic early-warning system built to forecast student performance and proactively identify students at risk of academic failure. This project combines machine learning (XGBoost) with computer vision (Groq API) in a sleek, modern Streamlit interface.

## 🚀 Key Features

*   **Predictive Analytics:** Classifies expected student performance into four categories: `Distinction`, `First Class`, `Pass`, and `At Risk`.
*   **High-Confidence XGBoost Model:** Utilizes a tuned XGBoost classifier pipeline equipped with SMOTE for handling imbalanced classes and Isotonic Calibration for highly accurate probability/confidence scores.
*   **AI Marksheet Scanning:** Integrates **Groq Vision API** (via `llama-3.2-11b-vision-preview`) to allow users to upload photos of report cards/marksheets. The AI automatically extracts the student's CGPA, subject-wise marks, and percentages, seamlessly autofilling the prediction form.
*   **Batch Processing:** Upload CSV files containing hundreds of student records to generate bulk predictions and confidence scores in seconds.
*   **Advanced Feature Engineering:** Computes 47 high-impact features including weighted previous grades, study efficiency, family involvement scores, and risk composites.
*   **Visual Analytics Dashboard:** Built-in model evaluation tab featuring Confusion Matrices, ROC-AUC curves, Feature Importance charts, and Correlation Heatmaps.
*   **Premium Modern UI:** A fully custom-styled, formal, and responsive Streamlit interface featuring dynamic probability charts, confidence gauges, and an innovative, minimalist color palette.

## 🛠️ Technology Stack

*   **Machine Learning:** `scikit-learn`, `xgboost`, `imbalanced-learn`
*   **Computer Vision / GenAI:** `groq` (Llama 3.2 Vision)
*   **Web Framework:** `streamlit`
*   **Data Processing:** `pandas`, `numpy`
*   **Visualizations:** `matplotlib`, `seaborn`

## 📊 Model Performance

The current classification model boasts the following evaluation metrics on unseen test data:
*   **Accuracy:** 83.5%
*   **F1 Score (Weighted):** 83.2%
*   **ROC-AUC (One-vs-Rest):** 96.8%
*   **Average Confidence on Correct Predictions:** ~91.0%

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
*(Ensure you have `streamlit`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`, and `groq` installed).*

### 3. Generate the Model (Optional, if you want to retrain)
```bash
python train_model.py
python analysis.py
```
This will train the XGBoost model, generate the preprocessor artifacts, and create the evaluation plots in the `/plots` folder.

### 4. Run the Application
```bash
streamlit run app.py
```

### 5. Marksheet Scanning (Groq API)
To use the AI marksheet scanning feature, you will need a free API key from [Groq](https://console.groq.com/). You can enter this key directly into the sidebar of the web app.

## 🗂️ Project Structure

*   `app.py`: The main Streamlit web application.
*   `train_model.py`: Script to train, tune, calibrate, and evaluate the XGBoost model.
*   `preprocess.py`: Contains the data preprocessing pipeline and feature engineering logic.
*   `analysis.py`: Generates evaluation visualizations (ROC curves, feature importances, etc.).
*   `model.pkl / preprocessor.pkl`: Saved artifacts used by the web app for inference.
*   `plots/`: Directory containing dynamically generated model evaluation graphs.
*   `.streamlit/config.toml`: Custom theme configuration for the Streamlit app.

---
*Developed for early risk detection and academic excellence.*
