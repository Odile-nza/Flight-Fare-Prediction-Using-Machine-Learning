# ✈️ Flight Fare Prediction Using Machine Learning

## Project Overview
An end-to-end machine learning pipeline for predicting flight fares based on key travel and airline information from Bangladesh. This project applies the full data science workflow — from problem framing and data cleaning to model training, evaluation, optimization, and deployment.

---

## Dataset
- **Source:** [Flight Price Dataset of Bangladesh](https://www.kaggle.com/datasets/mahatiratusher/flight-price-dataset-of-bangladesh)
- **Size:** 57,000 rows × 17 columns
- **Target Variable:** Total Fare (BDT)
- **Key Features:** Airline, Source, Destination, Class, Duration, Stopovers, Aircraft Type, Booking Source, Seasonality, Days Before Departure

---

## Project Structure

```
flight_fare_project/
├── app/
│   ├── app.py                   # Streamlit web app for live predictions
│   ├── api.py                   # Flask REST API endpoint
│   └── save_model.py            # Script to train and save the model
├── dags/
│   └── flight_fare_retrain.py   # Airflow DAG for scheduled retraining
├── data/
│   └── Flight_Price_Dataset_of_Bangladesh.csv
├── models/
│   ├── gb_model.pkl             # Trained Gradient Boosting model
│   └── feature_cols.pkl         # Feature column names
├── notebook/
│   └── flight_fare.ipynb        # Complete ML notebook (all 6 steps)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Project Steps

### Step 1 — Problem Definition & Data Understanding
- Defined ML task as **Supervised Regression**
- Target variable: **Total Fare (BDT)**
- Inspected dataset structure using `.info()`, `.describe()`, `.head()`
- Key observations:
  - Zero null values across all 17 columns
  - Zero duplicate rows
  - Zero negative fares
  - 24 airlines, 8 source airports, 20 destination airports
  - Fare range: 1,801 BDT to 558,987 BDT

---

### Step 2 — Data Cleaning & Preprocessing

**Cleaning:**
- Parsed date columns from string to datetime format
- Verified no missing values, duplicates, or negative fares
- Dropped redundant columns: Source Name, Destination Name, raw datetime columns

**Feature Engineering:**
| Feature | Description |
|---|---|
| `Dest_Tier` | LongHaul / Regional / Domestic based on destination |
| `Duration_Tier` | Short (<1hr) / Medium (1-3hr) / Long (3hr+) |
| `Is_WideBody` | 1 if Boeing 737/777/787 or Airbus A350 |
| `Is_Premium` | 1 if Business or First Class |
| `Premium_LongHaul` | Interaction feature — Premium class on long-haul route |
| `Is_LastMinute` | 1 if booked ≤7 days before departure |
| `Is_EarlyBooking` | 1 if booked ≥60 days before departure |
| `Is_PeakSeason` | 1 if Eid or Hajj season |
| `Route` | Source + Destination combined (e.g. DAC_LHR) |

**Encoding & Scaling:**
- One-hot encoded 10 categorical columns using `pd.get_dummies(drop_first=True)`
- Applied `StandardScaler` on training data only (to prevent data leakage)
- Final feature matrix: **227 features**
- Train/Test split: **80% train (45,600 rows) / 20% test (11,400 rows)**

---

### Step 3 — Exploratory Data Analysis (EDA)

**Key Statistics:**
- Average fare by airline: Turkish Airlines highest (75,547 BDT), Vistara lowest (67,965 BDT)
- Average fare by class: First Class (120,764 BDT) vs Economy (30,002 BDT) — 4x difference
- Average fare by season: Hajj > Eid > Winter Holidays > Regular
- Most expensive routes: CXB→YYZ (117,849 BDT), CXB→LHR (116,668 BDT), CXB→JFK (116,476 BDT)
- Most popular routes: DAC→DXB, RJH→SIN (highest frequency)

**Visualisations:**
1. Average Fare by Airline (horizontal bar chart)
2. Total Fare Distribution (histogram — right-skewed, mean 71K vs median 41K)
3. Fare Variation Across Seasons (boxplot — Hajj has widest spread)
4. Feature Correlation Heatmap (Duration: 0.35, time features: ~0.00)

**Correlation Highlights:**
- Duration and Total Fare: **0.35** (moderate positive)
- Days Before Departure: **-0.08** (very weak negative)
- Month, Weekday, Hour: **~0.00** (time barely matters)

---

### Step 4 — Baseline Model (Linear Regression)

| Metric | Without Log | With Log Transform |
|---|---|---|
| R² | 0.6057 | **0.6512** |
| MAE | 37,506 BDT | **28,538 BDT** |
| RMSE | 51,268 BDT | **48,221 BDT** |

- Log transformation of target improved R² by **+0.0455**
- Residuals are approximately normally distributed — no systematic bias
- Model struggles with high-fare routes above 200K BDT

---

### Step 5 — Advanced Modeling & Optimization

**Model Comparison Table:**

| Model | R² | MAE (BDT) | RMSE (BDT) | CV R² | Notes |
|---|---|---|---|---|---|
| **Gradient Boosted Trees ★** | **0.6785** | **28,042** | **46,296** | **0.6835** | GridSearchCV tuned |
| Random Forest | 0.6761 | 27,871 | 46,466 | 0.6796 | n_est=200, max_depth=10 |
| Decision Tree | 0.6728 | 28,091 | 46,706 | 0.6807 | max_depth=5 |
| Linear Regression | 0.6512 | 28,538 | 48,221 | 0.6512 | Log transform applied |
| Ridge Regression | 0.6512 | 28,538 | 48,223 | 0.8926 | alpha=10, GridSearchCV |
| Lasso Regression | 0.6506 | 28,543 | 48,260 | 0.8929 | alpha=0.001, GridSearchCV |

**Best Model: Gradient Boosted Trees**
- Best params: `learning_rate=0.05, max_depth=3, min_samples_leaf=5, n_estimators=200`
- Tuned using `GridSearchCV` with 3-fold cross-validation
- CV R² (0.6835) very close to Test R² (0.6785) — no overfitting

**Regularisation:**
- Ridge (L2) — shrinks all coefficients gradually towards zero
- Lasso (L1) — drives some coefficients to exactly zero (automatic feature selection)
- Demonstrated via coefficient shrinkage path plots

---

### Step 6 — Model Interpretation & Insights

**Top 15 Feature Importances (Gradient Boosted Trees):**

| Rank | Feature | Importance |
|---|---|---|
| 1 | Premium_LongHaul | 0.56 |
| 2 | Class_First Class | 0.21 |
| 3 | Dest_Tier_Regional | 0.14 |
| 4 | Duration (hrs) | 0.02 |
| 5 | Days Before Departure | 0.02 |
| 6 | Is_WideBody | 0.01 |
| 7 | Class_Economy | 0.01 |
| 8 | Seasonality_Regular | 0.01 |

**Key Insights:**

1. **Premium_LongHaul is the #1 predictor** — Business/First Class passengers on long-haul routes pay dramatically more. This engineered interaction feature captured the most important signal.

2. **Travel class creates a 4x price gap** — First Class (120K BDT avg) vs Economy (30K BDT avg) on the same route.

3. **Destination tier drives pricing** — Long-haul international routes (JFK, LHR, YYZ) avg ~110K BDT vs domestic routes avg ~7.6K BDT.

4. **Seasonality matters** — Hajj season has the highest and most variable fares. Eid pushes fares ~50% higher than Regular season.

5. **Time features barely matter** — Month, Weekday, and Hour have near-zero importance. When you fly matters less than where and how.

6. **Gradient Boosting outperforms linear models** — confirms non-linear relationships exist between features and fare.

**Recommendations for travellers:**
- Book Economy class on domestic routes for lowest fares
- Avoid Hajj and Eid seasons for long-haul international travel
- Book 60+ days in advance to avoid last-minute price surges
- Wide-body aircraft routes (Boeing 777/787) signal expensive long-haul pricing

---

## Stretch Challenges

### ✅ 1. Streamlit App — Live Fare Predictor

An interactive web app where users can input flight details and get an instant fare prediction.

**Run the app:**
```bash
cd app
python save_model.py   # train and save model first
streamlit run app.py
```

**Features:**
- Dropdown menus for Airline, Source, Destination, Class, Aircraft, Stopovers, Booking Source, Seasonality
- Sliders for Duration and Days Before Departure
- Instant fare prediction with flight summary

---

### ✅ 2. Flask REST API

A REST API endpoint that accepts flight details as JSON and returns a predicted fare.

**Run the API:**
```bash
cd app
python api.py
# API runs on http://127.0.0.1:5000
```

**Endpoints:**
- `GET /` — API info and version
- `POST /predict` — Predict fare from flight details

**Example request:**
```json
POST http://127.0.0.1:5000/predict
Content-Type: application/json

{
  "airline": "British Airways",
  "source": "DAC",
  "destination": "LHR",
  "travel_class": "Business",
  "stopovers": "1 Stop",
  "aircraft": "Boeing 787",
  "booking_source": "Online Website",
  "seasonality": "Regular",
  "duration": 10.5,
  "days_before": 30
}
```

**Example response:**
```json
{
  "status": "success",
  "predicted_fare": 185432.50,
  "currency": "BDT",
  "input": { ... }
}
```

---

### ✅ 3. Airflow Pipeline — Scheduled Retraining

An Apache Airflow DAG that automatically retrains the ML model after the main data pipeline completes.

**DAG: `flight_fare_ml_retrain`**

```
wait_for_pipeline → retrain_model → log_results
```

- **wait_for_pipeline** — `ExternalTaskSensor` waits for `flight_price_analysis_bangladesh` DAG to finish
- **retrain_model** — Pulls latest data from PostgreSQL, engineers features, retrains Gradient Boosting model, saves updated `gb_model.pkl`
- **log_results** — Logs R² and MAE metrics to Airflow logs

**Setup:**
```bash
# Copy DAG to your Airflow dags folder
copy dags/flight_fare_retrain.py <airflow_project>/dags/

# Restart Airflow scheduler to detect new DAG
docker-compose restart airflow-scheduler
```

**Schedule:** `@daily` — runs every day at 02:00

---

## Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/Odile-nza/Flight-Fare-Prediction-Using-Machine-Learning.git
cd Flight-Fare-Prediction-Using-Machine-Learning

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train and save the model
python app/save_model.py

# 5. Run Streamlit app
streamlit run app/app.py

# 6. Run REST API
python app/api.py
```

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
flask
streamlit
jupyter
ipykernel
```

---

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.11 |
| Data Manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Web App | Streamlit |
| REST API | Flask |
| Pipeline Orchestration | Apache Airflow |
| Containerisation | Docker |
| Version Control | Git, GitHub |

---

## Results Summary

| Metric | Value |
|---|---|
| Best Model | Gradient Boosted Trees |
| R² Score | 0.6785 |
| MAE | 28,042 BDT |
| RMSE | 46,296 BDT |
| CV R² | 0.6835 |
| Features Used | 227 |
| Training Rows | 45,600 |
| Test Rows | 11,400 |

---
