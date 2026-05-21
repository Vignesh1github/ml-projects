# 📊 Customer Churn Prediction

**Predicting telecom customer churn using Machine Learning**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange.svg)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io)

---

## 📌 Problem Statement

Telecom companies lose significant revenue due to customer churn. This project builds an end-to-end ML pipeline to **predict which customers are likely to churn** so that retention teams can act proactively.

---

## 🔍 Key Findings (EDA)

- Overall churn rate: **26.5%**
- Month-to-month customers churn at **42.7%** vs only **2.8%** for 2-year contracts — **3× higher risk**
- Customers with tenure < 12 months are at highest churn risk
- Higher monthly charges strongly correlate with churn
- Lack of tech support is a significant churn driver for fiber optic users

---

## 🤖 Models & Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 80.3% | 0.843 |
| **Random Forest** | **84.1%** | **0.876** |

Best model: **Random Forest** with ROC-AUC of **0.876**

---

## 🗂️ Project Structure

```
customer-churn-prediction/
│
├── churn_prediction.py   # Main ML pipeline (EDA + training + evaluation)
├── app.py                # Streamlit web app for live predictions
├── requirements.txt      # Dependencies
├── eda_plots.png         # EDA visualizations
├── model_results.png     # Confusion matrix + ROC curve
└── feature_importance.png
```

---

## ⚙️ How to Run

### 1. Clone the repo
```bash
git clone https://github.com/Vignesh1github/ml-projects.git
cd ml-projects/customer-churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
Save as `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder.

### 4. Run the ML pipeline
```bash
python churn_prediction.py
```

### 5. Launch the Streamlit app
```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

- **Python** — Core language
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — ML models (Random Forest, Logistic Regression)
- **Matplotlib / Seaborn** — Visualizations
- **Streamlit** — Interactive web app

---

## 📈 Skills Demonstrated

- End-to-end ML pipeline (EDA → Feature Engineering → Modeling → Evaluation)
- Binary classification with imbalanced classes
- Feature importance analysis
- Interactive app deployment with Streamlit

---

**Author:** Vigneshwaran M | [LinkedIn](https://linkedin.com/in/vigneshwaran-m-80b649265) | [GitHub](https://github.com/Vignesh1github)
