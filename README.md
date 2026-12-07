# FlightDelay AI — Flight Delay Prediction System

A dual-stage Machine Learning and Flask web application for predicting Indian domestic flight delays (`> 15` minutes) and estimating expected delay duration in minutes using pre-flight observable attributes.

## Features
- **Binary Delay Classification:** Compares Logistic Regression, Random Forest (`65.07%` accuracy, `0.7014` ROC-AUC), and XGBoost (`64.90%` accuracy).
- **Delay Duration Regression:** Uses an XGBoost Regressor (`±23.2` min MAE) to estimate delay duration in minutes and hours.
- **Interactive Flask Web App:**
  - Real-time prediction form with JSON validation (`/api/validate`) and route distance lookup (`/api/distance`).
  - Interactive Leaflet.js map displaying origin/destination hubs across 11 major Indian airports (`DEL`, `BOM`, `BLR`, `HYD`, `MAA`, `CCU`, `COK`, `PNQ`, `GOI`, `AMD`, `VTZ`).
  - Model Analytics Dashboard (`/dashboard`) with Chart.js visualizations and evaluation plots.
  - Prediction History log (`/history`).

## Project Structure
```text
├── app.py                  # Flask web application & API routes
├── generate_dataset.py     # Dataset generator (15,000 flight records)
├── train_model.py          # ML training & evaluation pipeline
├── run.py                  # End-to-end runner script
├── requirements.txt        # Python dependencies
├── data/
│   └── airline_delay_dataset.csv
├── models/
│   ├── best_model.pkl
│   ├── delay_regressor.pkl
│   ├── encoders.pkl
│   ├── feature_cols.pkl
│   └── metrics.json
├── static/
│   ├── css/style.css
│   └── images/             # Generated evaluation plots
└── templates/              # Jinja2 HTML templates
```

## Setup & Run
```bash
pip install -r requirements.txt
python app.py
```
Then open `http://localhost:5000` in your browser. To regenerate the dataset and retrain models from scratch:
```bash
python run.py
```
