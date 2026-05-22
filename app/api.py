# ============================================================
# Flight Fare Prediction — REST API (Flask)
# ============================================================

from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# ── Load model + features ────────────────────────────────────
model        = joblib.load('gb_model.pkl')
feature_cols = joblib.load('feature_cols.pkl')

# ── Feature engineering function ─────────────────────────────
def engineer_features(data):
    long_haul = ['JFK','KUL','LHR','YYZ','DXB','SIN','BKK','JED','DOH','IST']
    regional  = ['CCU','DEL']

    destination  = data.get('destination', 'DAC')
    travel_class = data.get('travel_class', 'Economy')
    aircraft     = data.get('aircraft', 'Airbus A320')
    seasonality  = data.get('seasonality', 'Regular')
    source       = data.get('source', 'DAC')
    duration     = float(data.get('duration', 3.0))
    days_before  = int(data.get('days_before', 30))

    dest_tier  = ('LongHaul' if destination in long_haul
                  else ('Regional' if destination in regional else 'Domestic'))
    dur_tier   = ('Short' if duration <= 1
                  else ('Medium' if duration <= 3 else 'Long'))

    is_widebody      = int(aircraft in ['Boeing 737','Boeing 777','Boeing 787','Airbus A350'])
    is_premium       = int(travel_class in ['Business','First Class'])
    is_lastminute    = int(days_before <= 7)
    is_earlybooking  = int(days_before >= 60)
    is_peakseason    = int(seasonality in ['Eid','Hajj'])
    premium_longhaul = int(is_premium and dest_tier == 'LongHaul')
    route            = f"{source}_{destination}"

    row = {
        'Duration (hrs)'       : duration,
        'Days Before Departure': days_before,
        'Dep_Month'            : data.get('month', 6),
        'Dep_Weekday'          : data.get('weekday', 2),
        'Is_WideBody'          : is_widebody,
        'Is_Premium'           : is_premium,
        'Is_LastMinute'        : is_lastminute,
        'Is_EarlyBooking'      : is_earlybooking,
        'Is_PeakSeason'        : is_peakseason,
        'Premium_LongHaul'     : premium_longhaul,
        f'Airline_{data.get("airline", "")}'        : 1,
        f'Source_{source}'                          : 1,
        f'Destination_{destination}'                : 1,
        f'Class_{travel_class}'                     : 1,
        f'Stopovers_{data.get("stopovers", "Direct")}' : 1,
        f'Aircraft Type_{aircraft}'                 : 1,
        f'Booking Source_{data.get("booking_source", "Direct Booking")}' : 1,
        f'Seasonality_{seasonality}'                : 1,
        f'Route_{route}'                            : 1,
        f'Dest_Tier_{dest_tier}'                    : 1,
        f'Duration_Tier_{dur_tier}'                 : 1,
    }
    return row

# ── Routes ───────────────────────────────────────────────────
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message' : '✈️ Flight Fare Prediction API',
        'version' : '1.0',
        'endpoint': '/predict  (POST)'
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        row      = engineer_features(data)
        input_df = pd.DataFrame([{col: row.get(col, 0) for col in feature_cols}])
        pred     = model.predict(input_df)[0]

        return jsonify({
            'status'         : 'success',
            'predicted_fare' : round(float(pred), 2),
            'currency'       : 'BDT',
            'input'          : data
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ── Run ──────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)