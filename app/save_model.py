# ============================================================
# Save trained model and feature columns for Streamlit app
# ============================================================

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble        import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

CSV_PATH = "Flight_Price_Dataset_of_Bangladesh.csv"
df = pd.read_csv(CSV_PATH)

# ── Feature engineering ──────────────────────────────────────
df['Departure Date & Time'] = pd.to_datetime(df['Departure Date & Time'], dayfirst=True)
df['Dep_Month']    = df['Departure Date & Time'].dt.month
df['Dep_Weekday']  = df['Departure Date & Time'].dt.dayofweek

long_haul = ['JFK','KUL','LHR','YYZ','DXB','SIN','BKK','JED','DOH','IST']
regional  = ['CCU','DEL']
domestic  = ['DAC','CGP','CXB','ZYL','JSR','BZL','RJH','SPD']

df['Dest_Tier'] = df['Destination'].apply(
    lambda x: 'LongHaul' if x in long_haul
    else ('Regional' if x in regional else 'Domestic')
)
df['Duration_Tier'] = pd.cut(df['Duration (hrs)'],
                              bins=[0, 1, 3, 16],
                              labels=['Short','Medium','Long'])
df['Is_WideBody']      = df['Aircraft Type'].isin(
                         ['Boeing 737','Boeing 777','Boeing 787','Airbus A350']).astype(int)
df['Is_Premium']       = df['Class'].isin(['Business','First Class']).astype(int)
df['Is_LastMinute']    = (df['Days Before Departure'] <= 7).astype(int)
df['Is_EarlyBooking']  = (df['Days Before Departure'] >= 60).astype(int)
df['Is_PeakSeason']    = df['Seasonality'].isin(['Eid','Hajj']).astype(int)
df['Premium_LongHaul'] = df['Is_Premium'] * (df['Dest_Tier'] == 'LongHaul').astype(int)
df['Route']            = df['Source'] + '_' + df['Destination']

# ── Drop columns ─────────────────────────────────────────────
drop_cols = ['Departure Date & Time', 'Arrival Date & Time',
             'Source Name', 'Destination Name',
             'Base Fare (BDT)', 'Tax & Surcharge (BDT)']
df.drop(columns=drop_cols, inplace=True)

# ── Encode ───────────────────────────────────────────────────
TARGET   = 'Total Fare (BDT)'
cat_cols = ['Airline','Source','Destination','Class','Stopovers',
            'Aircraft Type','Booking Source','Seasonality',
            'Route','Dest_Tier','Duration_Tier']

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
bool_cols  = df_encoded.select_dtypes(include='bool').columns.tolist()
df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

feature_cols = [c for c in df_encoded.columns if c != TARGET]
X = df_encoded[feature_cols]
y = df_encoded[TARGET]

# ── Train ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")
model = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.05,
    max_depth=3, min_samples_leaf=5,
    random_state=42
)
model.fit(X_train, y_train)

# ── Save ─────────────────────────────────────────────────────
joblib.dump(model,        'gb_model.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')

print("✓ Model saved    → gb_model.pkl")
print("✓ Features saved → feature_cols.pkl")
print(f"  Features: {len(feature_cols)}")