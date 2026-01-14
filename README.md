# Credit Card Fraud Detection

A machine learning-based fraud detection system that identifies fraudulent credit card transactions using XGBoost and other classification algorithms.

## Overview

This project builds and deploys a fraud detection model trained on credit card transaction data. It includes:
- Data preprocessing and feature engineering
- Model training and evaluation
- Streamlit web application for real-time predictions
- Model persistence and deployment

## Tech Stack

- **Machine Learning**: XGBoost, scikit-learn
- **Data Processing**: pandas, numpy
- **Web App**: Streamlit
- **Serialization**: joblib
- **Python Version**: 3.8+

## Project Structure

```
.
├── app.py                      # Streamlit web interface for predictions
├── fraud_detection.ipynb       # Jupyter notebook with analysis & training
├── fraud_model.h5              # Trained model weights
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (not committed)
├── .gitignore                  # Git ignore file
├── README.md                   # This file
├── train_transaction.csv       # Training transaction data
├── train_identity.csv          # Training identity data
├── test_transaction.csv        # Test transaction data
├── test_identity.csv           # Test identity data
└── sample_submission.csv       # Sample submission format
```

## Setup

### 1) Clone the repository
```bash
git clone <your-repo-url>
cd credit-card-fraud
```

### 2) Create a virtual environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Set up environment variables (optional)
Create a `.env` file in the project root for any API keys or configuration:
```env
# Example
MODEL_PATH=fraud_model.h5
THRESHOLD=0.5
```

## Usage

### Run the Streamlit App
```bash
streamlit run app.py
```
The app will open at `http://localhost:8501` where you can:
- Input transaction details
- Get fraud prediction (Fraud / Legitimate)
- View prediction confidence

### Run the Jupyter Notebook
```bash
jupyter notebook fraud_detection.ipynb
```
This notebook contains:
- Exploratory Data Analysis (EDA)
- Feature engineering
- Model training and evaluation
- Performance metrics

## Model Details

- **Algorithm**: XGBoost
- **Features**: 100+ engineered features from transaction and identity data
- **Target**: Binary classification (Fraud / Legitimate)
- **Performance**: [Add your model metrics here, e.g., AUC=0.95, Precision=0.92]

## Dataset

The project uses the IEEE-CIS Fraud Detection dataset containing:
- **Transaction Data**: 590,540 transactions with 394 features
- **Identity Data**: Device and identity information for 144,233 transactions

## Dependencies

See `requirements.txt`:
- streamlit
- pandas
- numpy
- scikit-learn
- xgboost
- joblib

## Future Improvements

- [ ] Add real-time model retraining
- [ ] Integrate with production database
- [ ] Implement SHAP explainability
- [ ] Add more evaluation metrics
- [ ] Deploy to cloud (AWS/GCP/Azure)

## Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## License

This project is open source and available under the MIT License.

## Contact

For questions or feedback, feel free to reach out!
