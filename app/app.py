# ============================================================
# Flight Fare Prediction — Streamlit App
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import GradientBoostingRegressor

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Flight Fare Predictor",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Flight Fare Predictor")
st.subheader("Bangladesh Flight Price Prediction")
st.markdown("---")

# ── Input form ───────────────────────────────────────────────
st.header("Enter Flight Details")

col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox("Airline", [
        'Air Arabia', 'Air Astra', 'Air India', 'AirAsia',
        'Biman Bangladesh Airlines', 'British Airways', 'Cathay Pacific',
        'Emirates', 'Etihad Airways', 'FlyDubai', 'Gulf Air', 'IndiGo',
        'Kuwait Airways', 'Lufthansa', 'Malaysian Airlines', 'NovoAir',
        'Qatar Airways', 'Saudia', 'Singapore Airlines', 'SriLankan Airlines',
        'Thai Airways', 'Turkish Airlines', 'US-Bangla Airlines', 'Vistara'
    ])
    source = st.selectbox("Source Airport", [
        'BZL', 'CGP', 'CXB', 'DAC', 'JSR', 'RJH', 'SPD', 'ZYL'
    ])
    destination = st.selectbox("Destination Airport", [
        'BZL', 'BKK', 'CCU', 'CGP', 'CXB', 'DAC', 'DEL', 'DOH',
        'DXB', 'IST', 'JED', 'JFK', 'JSR', 'KUL', 'LHR',
        'RJH', 'SIN', 'SPD', 'YYZ', 'ZYL'
    ])
    travel_class = st.selectbox("Class", ['Economy', 'Business', 'First Class'])

with col2:
    stopovers    = st.selectbox("Stopovers", ['Direct', '1 Stop', '2 Stops'])
    aircraft     = st.selectbox("Aircraft Type", [
        'Airbus A320', 'Airbus A350', 'Boeing 737', 'Boeing 777', 'Boeing 787'
    ])
    booking_src  = st.selectbox("Booking Source", [
        'Direct Booking', 'Online Website', 'Travel Agency'
    ])
    seasonality  = st.selectbox("Seasonality", [
        'Regular', 'Eid', 'Hajj', 'Winter Holidays'
    ])

duration      = st.slider("Duration (hrs)", 0.5, 16.0, 3.0, 0.5)
days_before   = st.slider("Days Before Departure", 1, 90, 30)

st.markdown("---")

# ── Feature engineering ──────────────────────────────────────
def engineer_features(airline, source, destination, travel_class,
                       stopovers, aircraft, booking_src, seasonality,
                       duration, days_before):

    long_haul  = ['JFK','KUL','LHR','YYZ','DXB','SIN','BKK','JED','DOH','IST']
    regional   = ['CCU','DEL']
    domestic   = ['DAC','CGP','CXB','ZYL','JSR','BZL','RJH','SPD']

    dest_tier  = ('LongHaul' if destination in long_haul
                  else ('Regional' if destination in regional else 'Domestic'))
    dur_tier   = ('Short' if duration <= 1
                  else ('Medium' if duration <= 3 else 'Long'))
    is_widebody     = int(aircraft in ['Boeing 737','Boeing 777','Boeing 787','Airbus A350'])
    is_premium      = int(travel_class in ['Business','First Class'])
    is_lastminute   = int(days_before <= 7)
    is_earlybooking = int(days_before >= 60)
    is_peakseason   = int(seasonality in ['Eid','Hajj'])
    premium_longhaul= int(is_premium and dest_tier == 'LongHaul')
    route           = f"{source}_{destination}"

    row = {
        'Duration (hrs)'       : duration,
        'Days Before Departure': days_before,
        'Dep_Month'            : 6,
        'Dep_Weekday'          : 2,
        'Is_WideBody'          : is_widebody,
        'Is_Premium'           : is_premium,
        'Is_LastMinute'        : is_lastminute,
        'Is_EarlyBooking'      : is_earlybooking,
        'Is_PeakSeason'        : is_peakseason,
        'Premium_LongHaul'     : premium_longhaul,
        f'Airline_{airline}'             : 1,
        f'Source_{source}'               : 1,
        f'Destination_{destination}'     : 1,
        f'Class_{travel_class}'          : 1,
        f'Stopovers_{stopovers}'         : 1,
        f'Aircraft Type_{aircraft}'      : 1,
        f'Booking Source_{booking_src}'  : 1,
        f'Seasonality_{seasonality}'     : 1,
        f'Route_{route}'                 : 1,
        f'Dest_Tier_{dest_tier}'         : 1,
        f'Duration_Tier_{dur_tier}'      : 1,
    }
    return row

# ── Load model + feature cols ─────────────────────────────────
@st.cache_resource
def load_model():
    import joblib
    model        = joblib.load('gb_model.pkl')
    feature_cols = joblib.load('feature_cols.pkl')
    return model, feature_cols

# ── Predict button ────────────────────────────────────────────
if st.button("🔮 Predict Fare", type="primary"):
    try:
        model, feature_cols = load_model()

        row  = engineer_features(airline, source, destination, travel_class,
                                  stopovers, aircraft, booking_src, seasonality,
                                  duration, days_before)

        # Build input dataframe with all feature columns
        input_df = pd.DataFrame([{col: row.get(col, 0) for col in feature_cols}])

        pred = model.predict(input_df)[0]

        st.markdown("---")
        st.success(f"### Predicted Total Fare: **{pred:,.0f} BDT**")

        st.markdown("#### Flight Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Route",    f"{source} → {destination}")
        col2.metric("Class",    travel_class)
        col3.metric("Duration", f"{duration} hrs")

        col4, col5, col6 = st.columns(3)
        col4.metric("Airline",    airline)
        col5.metric("Season",     seasonality)
        col6.metric("Days Before", days_before)

    except Exception as e:
        st.error(f"Error: {e}. Make sure gb_model.pkl and feature_cols.pkl exist.")
        st.info("Run save_model.py first to generate the model files.")