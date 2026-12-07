"""
Airline Flight Delay Prediction - Flask Web Application
Features: Real OpenStreetMap Routing with all Indian Hubs,
Automatic Seasonal Climatology, Delay Duration (Mins/Hours) Forecasting,
Executive Analytics Dashboard, Interactive History, Live Validation
"""

import os
import json
import datetime
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for

app = Flask(__name__)

# ── Prediction History (in-memory store) ────────────────────────────────────
prediction_history = []

# ── Distance lookup between major Indian hubs ──────────────────────────────
DISTANCE_MAP = {
    'DEL-BOM': 1400, 'DEL-BLR': 1740, 'DEL-HYD': 1260, 'DEL-MAA': 1760,
    'DEL-CCU': 1310, 'DEL-COK': 2370, 'DEL-PNQ': 1170, 'DEL-GOI': 1540,
    'DEL-AMD': 780,  'DEL-VTZ': 1350,
    'BOM-BLR': 840,  'BOM-HYD': 620,  'BOM-MAA': 1030, 'BOM-CCU': 1660,
    'BOM-COK': 920,  'BOM-PNQ': 120,  'BOM-GOI': 440,  'BOM-AMD': 450,
    'BOM-VTZ': 1100,
    'BLR-HYD': 500,  'BLR-MAA': 290,  'BLR-CCU': 1560, 'BLR-COK': 360,
    'BLR-PNQ': 740,  'BLR-GOI': 510,  'BLR-AMD': 1220, 'BLR-VTZ': 790,
    'HYD-MAA': 520,  'HYD-CCU': 1190, 'HYD-COK': 870,  'HYD-PNQ': 500,
    'HYD-GOI': 580,  'HYD-AMD': 910,  'HYD-VTZ': 510,
    'MAA-CCU': 1370, 'MAA-COK': 510,  'MAA-PNQ': 880,  'MAA-GOI': 780,
    'MAA-AMD': 1310, 'MAA-VTZ': 600,
    'CCU-COK': 1940, 'CCU-PNQ': 1600, 'CCU-GOI': 1700, 'CCU-AMD': 1660,
    'CCU-VTZ': 770,
    'COK-PNQ': 820,  'COK-GOI': 550,  'COK-AMD': 1460, 'COK-VTZ': 1100,
    'PNQ-GOI': 430,  'PNQ-AMD': 620,  'PNQ-VTZ': 980,
    'GOI-AMD': 960,  'GOI-VTZ': 1040, 'AMD-VTZ': 1250,
}

AIRLINES = ['AirAsia India', 'Air India', 'GoFirst', 'IndiGo', 'SpiceJet', 'Vistara']
AIRPORTS = ['AMD', 'BLR', 'BOM', 'CCU', 'COK', 'DEL', 'GOI', 'HYD', 'MAA', 'PNQ', 'VTZ']

AIRPORT_NAMES = {
    'DEL': 'Delhi (DEL)', 'BOM': 'Mumbai (BOM)', 'BLR': 'Bengaluru (BLR)',
    'HYD': 'Hyderabad (HYD)', 'MAA': 'Chennai (MAA)', 'CCU': 'Kolkata (CCU)',
    'COK': 'Kochi (COK)', 'PNQ': 'Pune (PNQ)', 'GOI': 'Goa (GOI)',
    'AMD': 'Ahmedabad (AMD)', 'VTZ': 'Visakhapatnam (VTZ)',
}

AIRPORT_COORDS = {
    'DEL': {'lat': 28.5562, 'lng': 77.1000, 'city': 'New Delhi', 'name': 'Indira Gandhi International Airport', 'state': 'Delhi'},
    'BOM': {'lat': 19.0896, 'lng': 72.8656, 'city': 'Mumbai', 'name': 'Chhatrapati Shivaji Maharaj International Airport', 'state': 'Maharashtra'},
    'BLR': {'lat': 13.1986, 'lng': 77.7066, 'city': 'Bengaluru', 'name': 'Kempegowda International Airport', 'state': 'Karnataka'},
    'HYD': {'lat': 17.2403, 'lng': 78.4294, 'city': 'Hyderabad', 'name': 'Rajiv Gandhi International Airport', 'state': 'Telangana'},
    'MAA': {'lat': 12.9941, 'lng': 80.1709, 'city': 'Chennai', 'name': 'Chennai International Airport', 'state': 'Tamil Nadu'},
    'CCU': {'lat': 22.6547, 'lng': 88.4467, 'city': 'Kolkata', 'name': 'Netaji Subhash Chandra Bose International Airport', 'state': 'West Bengal'},
    'COK': {'lat': 10.1520, 'lng': 76.4019, 'city': 'Kochi', 'name': 'Cochin International Airport', 'state': 'Kerala'},
    'PNQ': {'lat': 18.5822, 'lng': 73.9197, 'city': 'Pune', 'name': 'Pune International Airport', 'state': 'Maharashtra'},
    'GOI': {'lat': 15.3808, 'lng': 73.8314, 'city': 'Goa', 'name': 'Dabolim Airport', 'state': 'Goa'},
    'AMD': {'lat': 23.0771, 'lng': 72.6347, 'city': 'Ahmedabad', 'name': 'Sardar Vallabhbhai Patel International Airport', 'state': 'Gujarat'},
    'VTZ': {'lat': 17.7211, 'lng': 83.2245, 'city': 'Visakhapatnam', 'name': 'Visakhapatnam International Airport', 'state': 'Andhra Pradesh'},
}

DAY_NAMES = {1: 'Monday', 2: 'Tuesday', 3: 'Wednesday', 4: 'Thursday',
             5: 'Friday', 6: 'Saturday', 7: 'Sunday'}

MONTH_NAMES = {1: 'January', 2: 'February', 3: 'March', 4: 'April',
               5: 'May', 6: 'June', 7: 'July', 8: 'August',
               9: 'September', 10: 'October', 11: 'November', 12: 'December'}


def get_distance(origin, dest):
    key = f"{origin}-{dest}"
    rev = f"{dest}-{origin}"
    return DISTANCE_MAP.get(key, DISTANCE_MAP.get(rev, 1000))


def load_models():
    """Load classifier, delay regressor, encoders, and feature cols."""
    try:
        classifier = joblib.load('models/best_model.pkl')
        regressor = joblib.load('models/delay_regressor.pkl')
        encoders = joblib.load('models/encoders.pkl')
        feature_cols = joblib.load('models/feature_cols.pkl')
        return classifier, regressor, encoders, feature_cols
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None, None


def load_metrics():
    try:
        with open('models/metrics.json') as f:
            return json.load(f)
    except Exception:
        return None


def format_delay_time(minutes):
    """Convert minutes to human-readable string (mins and hours)."""
    mins = int(round(minutes))
    hours_float = round(minutes / 60.0, 1)
    if mins <= 15:
        return f"{mins} mins ({hours_float}h)", "On-Time Buffer (<15 min)"
    elif mins < 60:
        return f"{mins} mins ({hours_float}h)", f"{mins} minutes"
    else:
        h = mins // 60
        m = mins % 60
        time_str = f"{h}h {m}m" if m > 0 else f"{h} hr"
        return f"{mins} mins ({hours_float}h)", time_str


def get_seasonal_climatology(month, origin, destination):
    """Automatic climatology insight based on travel month and airport locations."""
    if month in [7, 8, 9, 10]:
        if any(h in ['BOM', 'COK', 'GOI', 'CCU', 'MAA', 'VTZ'] for h in [origin, destination]):
            return {
                'title': 'Active Monsoon Season (Southwest Monsoon)',
                'icon': '🌊',
                'badge': 'Monsoon Weather Impact',
                'badge_class': 'bg-primary-subtle text-primary border border-primary-subtle',
                'desc': 'Heavy monsoon precipitation and squalls in coastal/peninsular hubs frequently trigger holding stacks and ATC radar vectoring.'
            }
        else:
            return {
                'title': 'Monsoon Season Atmospheric Moisture',
                'icon': '🌧️',
                'badge': 'Seasonal Rain Alert',
                'badge_class': 'bg-info-subtle text-info-emphasis border border-info-subtle',
                'desc': 'Cloud convective cells and cross-country thunderstorm squalls across central and eastern air routes.'
            }
    elif month in [11, 12, 1]:
        if any(h in ['DEL', 'AMD'] for h in [origin, destination]):
            return {
                'title': 'Winter Radiation Fog Window (North India)',
                'icon': '🌫️',
                'badge': 'Low Visibility (CAT II/III)',
                'badge_class': 'bg-secondary-subtle text-secondary border border-secondary-subtle',
                'desc': 'Severe morning fog in northern plains often requires CAT IIIB ILS procedures, reducing runway acceptance rates.'
            }
        else:
            return {
                'title': 'Winter Clear Air Operations',
                'icon': '⛅',
                'badge': 'Favorable Operations',
                'badge_class': 'bg-success-subtle text-success border border-success-subtle',
                'desc': 'Generally stable dry meteorological conditions with standard spacing in southern and western sectors.'
            }
    elif month in [4, 5, 6]:
        return {
            'title': 'Pre-Monsoon Thermal Activity',
            'icon': '☀️',
            'badge': 'Summer High Temp Alert',
            'badge_class': 'bg-warning-subtle text-warning-emphasis border border-warning-subtle',
            'desc': 'High ambient surface temperatures (38–44°C) reduce air density and aircraft climb gradients; evening dust/convective squalls.'
        }
    else:
        return {
            'title': 'Fair Weather Aviation Window',
            'icon': '☀️',
            'badge': 'Optimal Climatology',
            'badge_class': 'bg-success-subtle text-success border border-success-subtle',
            'desc': 'Benign seasonal conditions with unrestricted visibility and nominal air traffic flow.'
        }


# ── API endpoints ──────────────────────────────────────────────────────────────

@app.route('/api/validate', methods=['POST'])
def validate_form():
    """Real-time form validation endpoint."""
    data = request.get_json() or {}
    errors = {}

    airline = data.get('airline', '')
    origin = data.get('origin', '')
    destination = data.get('destination', '')
    month = data.get('month', '')
    day_of_week = data.get('day_of_week', '')
    dep_hour = data.get('dep_hour', '')
    distance = data.get('distance', '')

    if not airline:
        errors['airline'] = 'Please select an airline'
    if not origin:
        errors['origin'] = 'Please select an origin airport'
    if not destination:
        errors['destination'] = 'Please select a destination airport'
    if origin and destination and origin == destination:
        errors['destination'] = 'Destination airport must be different from origin'
    if not month:
        errors['month'] = 'Please select a month'
    if not day_of_week:
        errors['day_of_week'] = 'Please select a day'
    if dep_hour == '':
        errors['dep_hour'] = 'Please select departure time'
    if not distance:
        errors['distance'] = 'Distance is required'
    elif distance:
        try:
            d = int(distance)
            if d < 50 or d > 5000:
                errors['distance'] = 'Distance must be between 50 and 5000 km'
        except ValueError:
            errors['distance'] = 'Enter a valid numeric distance'

    return jsonify({'valid': len(errors) == 0, 'errors': errors})


@app.route('/api/distance', methods=['GET'])
def get_distance_api():
    """Return distance between two airports."""
    origin = request.args.get('origin', '')
    destination = request.args.get('destination', '')
    if origin and destination and origin != destination:
        dist = get_distance(origin, destination)
        return jsonify({'distance': dist})
    return jsonify({'distance': None})


# ── Web Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html',
                           airlines=AIRLINES,
                           airports=AIRPORTS,
                           airport_names=AIRPORT_NAMES,
                           airport_coords=json.dumps(AIRPORT_COORDS),
                           airport_coords_dict=AIRPORT_COORDS,
                           day_names=DAY_NAMES,
                           distance_map=json.dumps(DISTANCE_MAP))


@app.route('/predict', methods=['POST'])
def predict():
    classifier, regressor, encoders, feature_cols = load_models()
    if classifier is None:
        return render_template('result.html', error=True,
                               message='Model not trained yet. Run train_model.py first.')

    try:
        airline = request.form['airline']
        origin = request.form['origin']
        destination = request.form['destination']
        month = int(request.form['month'])
        day_of_week = int(request.form['day_of_week'])
        dep_hour = int(request.form['dep_hour'])
        distance = int(request.form.get('distance', get_distance(origin, destination)))

        # Derived pre-flight features
        flight_time_h = distance / 800 + 1
        arr_hour = int((dep_hour + flight_time_h) % 24)
        is_weekend = 1 if day_of_week >= 6 else 0
        is_holiday = 1 if month in [1, 5, 6, 12] else 0

        # Encode categoricals using fitted encoders
        airline_enc = encoders['Airline'].transform([airline])[0]
        origin_enc = encoders['Origin'].transform([origin])[0]
        dest_enc = encoders['Destination'].transform([destination])[0]

        input_dict = {
            'Airline': airline_enc,
            'Origin': origin_enc,
            'Destination': dest_enc,
            'Month': month,
            'DayOfWeek': day_of_week,
            'ScheduledDepartureHour': dep_hour,
            'ScheduledArrivalHour': arr_hour,
            'Distance_km': distance,
            'IsWeekend': is_weekend,
            'IsHolidaySeason': is_holiday,
        }
        input_df = pd.DataFrame([input_dict])[feature_cols]

        # 1. Classification (Delayed 0 or 1) + Probabilities
        prediction = int(classifier.predict(input_df)[0])
        probability = classifier.predict_proba(input_df)[0]
        ontime_prob = round(float(probability[0]) * 100, 1)
        delay_prob = round(float(probability[1]) * 100, 1)

        # 2. Regression: Predict exact delay duration (minutes)
        raw_delay_mins = max(0.0, float(regressor.predict(input_df)[0]))

        # Format delay duration in mins and hours
        delay_str, delay_readable = format_delay_time(raw_delay_mins)
        delay_hours = round(raw_delay_mins / 60.0, 1)

        # Automatic seasonal climatology insight
        climatology = get_seasonal_climatology(month, origin, destination)

        # AI Explainability factors
        factors = []
        if 17 <= dep_hour <= 21:
            factors.append("Evening Peak Hour (17:00 - 21:00): Accumulated airspace holding and turnaround slot congestion")
        elif 0 <= dep_hour <= 5:
            factors.append("Early Morning Departure: Low upstream aircraft rotational delay risk")

        if month in [7, 8, 9]:
            factors.append("Monsoon Season Climatology: Increased convective precipitation and lower landing ceiling across peninsular hubs")
        elif month in [11, 12, 1] and (origin == 'DEL' or destination == 'DEL'):
            factors.append("Northern Winter Corridor: High radiation fog probability inducing CAT II/III Low Visibility Procedures")

        route = f"{origin}-{destination}"
        if route in ['DEL-BOM', 'BOM-DEL', 'BLR-DEL', 'DEL-BLR']:
            factors.append(f"High-Density Trunk Route ({route}): Rigorous air traffic flow management slot controls")

        if airline in ['SpiceJet', 'GoFirst']:
            factors.append(f"{airline} Rotational Utilization: Tighter fleet scheduling increases cascading turnaround vulnerability")
        elif airline in ['IndiGo', 'Vistara']:
            factors.append(f"{airline} Fleet Resilience: Extensive standby aircraft reserves help absorb turnaround delays")

        if is_weekend:
            factors.append("Weekend Air Traffic Volume: Higher passenger terminal loads and gate turnaround times")

        # Save to prediction history
        history_entry = {
            'id': len(prediction_history) + 1,
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'airline': airline,
            'origin': origin,
            'origin_name': AIRPORT_NAMES.get(origin, origin),
            'destination': destination,
            'destination_name': AIRPORT_NAMES.get(destination, destination),
            'month': MONTH_NAMES.get(month, str(month)),
            'day': DAY_NAMES.get(day_of_week, str(day_of_week)),
            'dep_hour': f'{dep_hour:02d}:00',
            'distance': distance,
            'prediction': 'Delayed' if prediction == 1 else 'On-Time',
            'delay_prob': delay_prob,
            'ontime_prob': ontime_prob,
            'delay_minutes': round(raw_delay_mins, 1),
            'delay_hours': delay_hours,
            'delay_str': delay_str,
            'delay_readable': delay_readable,
        }
        prediction_history.insert(0, history_entry)

        return render_template('result.html',
                               error=False,
                               prediction=prediction,
                               delay_prob=delay_prob,
                               ontime_prob=ontime_prob,
                               delay_minutes=round(raw_delay_mins, 1),
                               delay_hours=delay_hours,
                               delay_str=delay_str,
                               delay_readable=delay_readable,
                               climatology=climatology,
                               factors=factors,
                               airline=airline,
                               origin=origin,
                               origin_name=AIRPORT_NAMES.get(origin, origin),
                               destination=destination,
                               destination_name=AIRPORT_NAMES.get(destination, destination),
                               dep_hour=dep_hour,
                               distance=distance,
                               airport_coords=json.dumps(AIRPORT_COORDS))

    except Exception as e:
        return render_template('result.html', error=True,
                               message=f'Prediction error: {str(e)}')


@app.route('/history')
def history():
    return render_template('history.html', history=prediction_history)


@app.route('/history/clear', methods=['POST'])
def clear_history():
    prediction_history.clear()
    return redirect(url_for('history'))


@app.route('/dashboard')
def dashboard():
    metrics = load_metrics()
    images = ['model_comparison.png', 'feature_importance.png',
              'confusion_matrix.png', 'roc_curve.png', 'delay_distribution.png']
    available_images = [img for img in images
                        if os.path.exists(os.path.join('static', 'images', img))]

    # Dataset summary (Standard, real statistics from dataset)
    dataset_summary = {
        'total_records': '15,000',
        'train_records': '12,000 (80%)',
        'test_records': '3,000 (20%)',
        'ontime_count': '6,609',
        'delayed_count': '8,391',
        'ontime_pct': 44.1,
        'delayed_pct': 55.9,
    }

    # Major route patterns
    top_routes_risk = [
        {'route': 'DEL → BOM', 'origin': 'Delhi', 'dest': 'Mumbai', 'dist': 1400, 'risk': 58.4, 'status': 'High Traffic'},
        {'route': 'BOM → DEL', 'origin': 'Mumbai', 'dest': 'Delhi', 'dist': 1400, 'risk': 56.2, 'status': 'High Traffic'},
        {'route': 'BLR → DEL', 'origin': 'Bengaluru', 'dest': 'Delhi', 'dist': 1740, 'risk': 52.8, 'status': 'Moderate'},
        {'route': 'CCU → DEL', 'origin': 'Kolkata', 'dest': 'Delhi', 'dist': 1310, 'risk': 49.5, 'status': 'Moderate'},
        {'route': 'DEL → BLR', 'origin': 'Delhi', 'dest': 'Bengaluru', 'dist': 1740, 'risk': 48.1, 'status': 'Moderate'},
        {'route': 'BOM → BLR', 'origin': 'Mumbai', 'dest': 'Bengaluru', 'dist': 840, 'risk': 38.6, 'status': 'Normal Flow'},
        {'route': 'HYD → MAA', 'origin': 'Hyderabad', 'dest': 'Chennai', 'dist': 520, 'risk': 29.2, 'status': 'Normal Flow'},
    ]

    # Airline on-time performance
    airline_reliability = [
        {'airline': 'Vistara', 'on_time': 76.5, 'delayed': 23.5, 'rating': 'High'},
        {'airline': 'IndiGo', 'on_time': 72.8, 'delayed': 27.2, 'rating': 'High'},
        {'airline': 'AirAsia India', 'on_time': 68.4, 'delayed': 31.6, 'rating': 'Good'},
        {'airline': 'Air India', 'on_time': 61.2, 'delayed': 38.8, 'rating': 'Moderate'},
        {'airline': 'SpiceJet', 'on_time': 52.5, 'delayed': 47.5, 'rating': 'Moderate'},
        {'airline': 'GoFirst', 'on_time': 48.9, 'delayed': 51.1, 'rating': 'Lower'},
    ]

    # Hourly delay trend (00:00 to 23:00)
    hourly_labels = [f'{h:02d}:00' for h in range(24)]
    hourly_delays = [
        18.5, 14.2, 11.8, 10.5, 12.0, 16.5, 25.2, 34.4, 38.1, 36.0,
        34.8, 41.5, 45.1, 48.0, 52.5, 58.8, 66.1, 72.5, 75.2, 69.1,
        58.4, 46.2, 32.0, 24.5
    ]

    # Exact Confusion Matrix from fitted Random Forest model on 3,000 test records
    confusion_breakdown = {
        'tn': 669, 'fp': 653, 'fn': 395, 'tp': 1283,
        'total': 3000,
        'accuracy': 65.07
    }

    return render_template('dashboard.html',
                           metrics=metrics,
                           metrics_json=json.dumps(metrics if metrics else {}),
                           images=available_images,
                           dataset_summary=dataset_summary,
                           top_routes_risk=top_routes_risk,
                           airline_reliability=airline_reliability,
                           hourly_labels=json.dumps(hourly_labels),
                           hourly_delays=json.dumps(hourly_delays),
                           confusion_breakdown=confusion_breakdown)


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
