# IEEE-CIS Credit Card Fraud Detection System

A machine learning-based credit card fraud detection system trained on the **IEEE-CIS Fraud Detection dataset** (from the Kaggle competition). The project utilizes a custom-tuned **XGBoost Classifier** to handle extreme class imbalance and features an interactive **Streamlit web application** for real-time inference.

## 🚀 Overview

This repository contains the complete pipeline for detecting fraudulent credit card transactions, including:
- **Data Engineering**: Integration of transaction and identity datasets, custom categorical encoding with scikit-learn's `OrdinalEncoder`, and robust handling of high-cardinality missing values.
- **Model Training**: A high-performance **XGBoost Classifier** utilizing histogram-based tree building (`tree_method='hist'`) and dynamic class-imbalance weighting (`scale_pos_weight` optimized based on positive/negative class counts).
- **Decision Optimization**: Threshold tuning at `0.80` to maximize classification metrics on the positive class.
- **Interactive UI**: A Streamlit dashboard ([app.py](file:///d:/ML%20projects/credit%20card%20fraud/app.py)) with user-friendly descriptions mapping low-level dataset codes (e.g., `card1` to "Primary Card ID", `addr1` to "Billing Address Region") to readable inputs, offering instantaneous probability assessment and risk alert categorization.

## 🛠️ Tech Stack

- **Machine Learning**: XGBoost, scikit-learn
- **Data Processing**: pandas, numpy
- **Web Interface**: Streamlit
- **Serialization**: joblib
- **Python Version**: 3.13+ (or 3.8+)

## 📁 Project Structure

```text
.
├── app.py                      # Streamlit application for transaction risk analysis
├── fraud detection.ipynb       # Jupyter notebook detailing EDA, model training, and evaluation
├── requirements.txt            # Python dependencies
├── ieee_xgb_model.pkl          # Trained XGBoost classifier
├── ieee_encoder.pkl            # Fitted OrdinalEncoder for categorical features
├── ieee_feature_cols.pkl       # List of features used during model training (432 features)
├── ieee_threshold.pkl          # Optimal classification threshold (0.80)
├── ieee_cat_cols.pkl           # List of categorical column names
├── ieee_num_cols.pkl           # List of numeric column names
└── .gitignore                  # Git ignore rules
```
*(Note: Large datasets like `train_transaction.csv`, `train_identity.csv`, etc., are excluded from version control via `.gitignore`.)*

## ⚙️ Setup & Installation

### 1) Clone the Repository
```bash
git clone <Link of the Repo>
cd "credit card fraud"
```

### 2) Create a Virtual Environment
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3) Install Dependencies
```bash
pip install -r requirements.txt
```

## 📊 Dataset Details

The model is trained on the IEEE-CIS Fraud Detection dataset, which contains transaction and identity features:
- **Transaction Data** (`train_transaction.csv`): Features like transaction amount, product codes, card details, address regions, and distance.
- **Identity Data** (`train_identity.csv`): Device details, operating system versions, and network connection properties.
- **Class Imbalance**: Legitimate transactions account for ~96.5%, while fraudulent transactions make up only ~3.5%.

## 📉 Model Performance

The XGBoost model is trained on an 80/20 train/test split. Due to the high class imbalance, `scale_pos_weight` is set to `27.58` (ratio of negative to positive training samples).

### Key Metrics on Test Set:
* **ROC-AUC Score**: `0.9512`
* **Final Chosen Threshold**: `0.80`

### Classification Report (at Threshold = 0.80):

```text
              precision    recall  f1-score   support

           0     0.9870    0.9894    0.9882    113975
           1     0.6873    0.6419    0.6638      4133

    accuracy                         0.9772    118108
   macro avg     0.8372    0.8157    0.8260    118108
weighted avg     0.9766    0.9772    0.9769    118108
```

### Confusion Matrix (at Threshold = 0.80):
- **True Negatives (Legitimate classified as Legitimate)**: `112,768`
- **False Positives (Legitimate classified as Fraud)**: `1,207`
- **False Negatives (Fraud classified as Legitimate)**: `1,480`
- **True Positives (Fraud classified as Fraud)**: `2,653`

## 🖥️ Usage

### Running the Streamlit App
To run the web application locally:
```bash
streamlit run app.py
```
This launches a browser-based dashboard allowing users to:
1. Enter raw transaction parameters (e.g., Transaction Amount, Product Category Code, Card Type, email domains).
2. Query the preprocessed outputs.
3. Obtain a predicted fraud probability along with a clear safety warning if risk exceeds the 80% threshold.

### Running the Notebook
To inspect the exploratory data analysis, data extraction, training runs, and evaluations:
```bash
jupyter notebook "fraud detection.ipynb"
```
