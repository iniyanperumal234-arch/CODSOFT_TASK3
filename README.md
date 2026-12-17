# Customer Churn Prediction

Uses the included 10,000-row `Churn_Modelling.csv` dataset and a Random Forest model.

## Features
- Full supplied dataset, not the 30-row teaching sample.
- Removes RowNumber, CustomerId and Surname identifiers.
- Imputes missing values and one-hot encodes categorical features.
- Stratified 80/20 train/test split.
- Reports accuracy, ROC-AUC, precision, recall, F1-score and confusion matrix.
- Saves the preprocessing + model pipeline and includes a Streamlit prediction form.

## Setup (Windows)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
Target: `Exited` (0 = stayed, 1 = left). Model output: `models/churn_model.joblib`.
