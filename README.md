# AI-ML-014: Intelligent Loan Default Prediction

## Run (Windows, VS Code terminal)
    python -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt
    .\venv\Scripts\python.exe train.py
    .\venv\Scripts\python.exe app.py
Open http://127.0.0.1:5000

First place data_for_training.csv in the data folder.

## Dataset (candidate source, confirm with your guide)
https://www.kaggle.com/datasets/mdriadulislam/loan-default-prediction-dataset
It is described as synthetic. Its listed columns have no savings, account_balance or loan_amount,
so the ratios that need them are skipped.

## Note
SMOTE plus class weights (as specified) compensates for imbalance twice; compare with and without.
