"""
Airline Flight Delay Prediction - Realistic Dataset Generator with Weather Conditions
Generates 15,000 realistic Indian domestic flights with pre-flight observable features:
Airline, Origin, Destination, Month, DayOfWeek, ScheduledDepartureHour, ScheduledArrivalHour,
Distance_km, WeatherCondition, WindSpeed_kmh, Visibility_km, Temperature_C, IsWeekend, IsHolidaySeason,
DelayMinutes (target continuous), Delayed (target binary: DelayMinutes > 15).
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

AIRLINES = ['IndiGo', 'Air India', 'SpiceJet', 'Vistara', 'GoFirst', 'AirAsia India']
AIRPORTS = ['AMD', 'BLR', 'BOM', 'CCU', 'COK', 'DEL', 'GOI', 'HYD', 'MAA', 'PNQ', 'VTZ']

DISTANCE_MAP = {
    ('DEL', 'BOM'): 1400, ('DEL', 'BLR'): 1740, ('DEL', 'HYD'): 1260,
    ('DEL', 'MAA'): 1760, ('DEL', 'CCU'): 1310, ('DEL', 'COK'): 2370,
    ('DEL', 'PNQ'): 1170, ('DEL', 'GOI'): 1540, ('DEL', 'AMD'): 780,
    ('DEL', 'VTZ'): 1350,
    ('BOM', 'BLR'): 840,  ('BOM', 'HYD'): 620,  ('BOM', 'MAA'): 1030,
    ('BOM', 'CCU'): 1660, ('BOM', 'COK'): 920,  ('BOM', 'PNQ'): 120,
    ('BOM', 'GOI'): 440,  ('BOM', 'AMD'): 450,  ('BOM', 'VTZ'): 1100,
    ('BLR', 'HYD'): 500,  ('BLR', 'MAA'): 290,  ('BLR', 'CCU'): 1560,
    ('BLR', 'COK'): 360,  ('BLR', 'PNQ'): 740,  ('BLR', 'GOI'): 510,
    ('BLR', 'AMD'): 1220, ('BLR', 'VTZ'): 790,
    ('HYD', 'MAA'): 520,  ('HYD', 'CCU'): 1190, ('HYD', 'COK'): 870,
    ('HYD', 'PNQ'): 500,  ('HYD', 'GOI'): 580,  ('HYD', 'AMD'): 910,
    ('HYD', 'VTZ'): 510,
    ('MAA', 'CCU'): 1370, ('MAA', 'COK'): 510,  ('MAA', 'PNQ'): 880,
    ('MAA', 'GOI'): 780,  ('MAA', 'AMD'): 1310, ('MAA', 'VTZ'): 600,
    ('CCU', 'COK'): 1940, ('CCU', 'PNQ'): 1600, ('CCU', 'GOI'): 1700,
    ('CCU', 'AMD'): 1660, ('CCU', 'VTZ'): 770,
    ('COK', 'PNQ'): 820,  ('COK', 'GOI'): 550,  ('COK', 'AMD'): 1460,
    ('COK', 'VTZ'): 1100,
    ('PNQ', 'GOI'): 430,  ('PNQ', 'AMD'): 620,  ('PNQ', 'VTZ'): 980,
    ('GOI', 'AMD'): 960,  ('GOI', 'VTZ'): 1040, ('AMD', 'VTZ'): 1250,
}

def get_distance(origin, dest):
    pair = (origin, dest) if (origin, dest) in DISTANCE_MAP else (dest, origin)
    return DISTANCE_MAP.get(pair, 1000)

WEATHER_TYPES = [
    'Clear',
    'Partly Cloudy',
    'Rain / Showers',
    'Thunderstorm',
    'Fog / Low Visibility',
    'Heavy Monsoon Rain'
]

# Baseline delay impact by weather condition (mean minutes added)
WEATHER_IMPACT = {
    'Clear': {'mean_delay': 3.0, 'wind_range': (5, 20), 'vis_range': (8.0, 10.0), 'temp_base': 28},
    'Partly Cloudy': {'mean_delay': 6.0, 'wind_range': (8, 25), 'vis_range': (6.0, 9.5), 'temp_base': 27},
    'Rain / Showers': {'mean_delay': 28.0, 'wind_range': (20, 40), 'vis_range': (2.5, 5.5), 'temp_base': 24},
    'Thunderstorm': {'mean_delay': 52.0, 'wind_range': (35, 65), 'vis_range': (1.0, 3.5), 'temp_base': 23},
    'Fog / Low Visibility': {'mean_delay': 46.0, 'wind_range': (3, 15), 'vis_range': (0.3, 1.8), 'temp_base': 14},
    'Heavy Monsoon Rain': {'mean_delay': 65.0, 'wind_range': (30, 60), 'vis_range': (0.8, 3.0), 'temp_base': 25},
}

AIRLINE_FACTORS = {
    'IndiGo': 0.82,       # Punctual, large fleet buffer
    'Vistara': 0.85,      # High on-time performance
    'Air India': 1.15,    # Legacy turnaround variability
    'SpiceJet': 1.35,     # Tighter fleet utilization, rotational delay risk
    'GoFirst': 1.40,      # High rotational sensitivity
    'AirAsia India': 1.05 # Moderate
}

BUSY_ROUTES = {('DEL', 'BOM'), ('BOM', 'DEL'), ('BLR', 'DEL'), ('DEL', 'BLR'),
               ('DEL', 'HYD'), ('HYD', 'DEL'), ('BOM', 'BLR'), ('BLR', 'BOM')}

NUM_SAMPLES = 15000

def generate_flight_record():
    airline = np.random.choice(AIRLINES)
    origin = np.random.choice(AIRPORTS)
    dest = np.random.choice([a for a in AIRPORTS if a != origin])
    month = np.random.randint(1, 13)
    day_of_week = np.random.randint(1, 8)
    dep_hour = np.random.randint(0, 24)
    distance = get_distance(origin, dest)

    flight_time_h = distance / 800 + 1
    arr_hour = int((dep_hour + flight_time_h) % 24)
    is_weekend = 1 if day_of_week >= 6 else 0
    is_holiday = 1 if month in [1, 5, 6, 12] else 0

    # Realistic Weather conditioned on Month & Location
    # Monsoon months (6, 7, 8, 9) in coastal/monsoon hubs (BOM, CCU, COK, GOI, MAA, PNQ)
    if month in [6, 7, 8, 9]:
        weather_probs = [0.15, 0.15, 0.30, 0.15, 0.03, 0.22]
    # Winter months (11, 12, 1) in North India (DEL, AMD, PNQ)
    elif month in [11, 12, 1]:
        if origin in ['DEL', 'AMD'] or dest in ['DEL', 'AMD']:
            weather_probs = [0.25, 0.20, 0.05, 0.03, 0.45, 0.02]
        else:
            weather_probs = [0.55, 0.30, 0.08, 0.02, 0.05, 0.00]
    # Summer / Pre-monsoon (4, 5) - convective thunderstorms
    elif month in [4, 5]:
        weather_probs = [0.50, 0.25, 0.10, 0.12, 0.02, 0.01]
    else:
        weather_probs = [0.65, 0.25, 0.07, 0.02, 0.01, 0.00]

    weather = np.random.choice(WEATHER_TYPES, p=weather_probs)
    w_info = WEATHER_IMPACT[weather]

    wind_speed = round(np.random.uniform(*w_info['wind_range']), 1)
    visibility = round(np.random.uniform(*w_info['vis_range']), 1)
    temperature = round(w_info['temp_base'] + np.random.normal(0, 4), 1)

    # Base operational delay from airline & fleet rotation
    carrier_multiplier = AIRLINE_FACTORS[airline]
    base_operational_delay = np.random.exponential(5.0 * carrier_multiplier)

    # Weather impact
    weather_delay = np.random.exponential(w_info['mean_delay'])

    # Airspace & Route congestion (NAS)
    nas_delay = np.random.exponential(7.0 if (origin, dest) in BUSY_ROUTES else 3.5)

    # Time of Day multiplier: Evening rush (17-21) has heavy cascading delays
    time_factor = 1.0
    if 17 <= dep_hour <= 21:
        time_factor = 1.45
    elif 8 <= dep_hour <= 11:
        time_factor = 1.15
    elif 0 <= dep_hour <= 5:
        time_factor = 0.65  # early flights rarely delayed by late inbound aircraft

    # Weekend & Holiday effect
    calendar_factor = 1.0
    if is_weekend: calendar_factor += 0.10
    if is_holiday: calendar_factor += 0.12

    # Calculate actual delay minutes
    raw_delay = (base_operational_delay + weather_delay + nas_delay) * time_factor * calendar_factor

    # Add realistic flight variance
    # Some flights recover time in the air; others take longer
    noise = np.random.normal(0, 3)
    final_delay_minutes = max(0.0, round(raw_delay + noise, 1))

    # Binary classification target: standard DGCA/FAA threshold is > 15 minutes
    delayed = 1 if final_delay_minutes > 15.0 else 0

    return {
        'Airline': airline,
        'Origin': origin,
        'Destination': dest,
        'Month': month,
        'DayOfWeek': day_of_week,
        'ScheduledDepartureHour': dep_hour,
        'ScheduledArrivalHour': arr_hour,
        'Distance_km': distance,
        'WeatherCondition': weather,
        'WindSpeed_kmh': wind_speed,
        'Visibility_km': visibility,
        'Temperature_C': temperature,
        'IsWeekend': is_weekend,
        'IsHolidaySeason': is_holiday,
        'DelayMinutes': final_delay_minutes,
        'Delayed': delayed
    }

def main():
    print("Generating 15,000 realistic domestic flights with observable pre-flight features...")
    records = [generate_flight_record() for _ in range(NUM_SAMPLES)]
    df = pd.DataFrame(records)

    delay_rate = df['Delayed'].mean()
    print(f"Total flights: {len(df):,}")
    print(f"Delayed rate: {delay_rate:.1%}")
    print(f"Average delay minutes (all flights): {df['DelayMinutes'].mean():.1f} mins")
    print(f"Average delay on delayed flights: {df[df['Delayed']==1]['DelayMinutes'].mean():.1f} mins")

    print("\nDelay rate by Weather Condition:")
    print(df.groupby('WeatherCondition').agg(
        Flights=('Delayed', 'count'),
        DelayedRate=('Delayed', lambda x: f"{x.mean():.1%}"),
        AvgDelayMin=('DelayMinutes', 'mean')
    ))

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/airline_delay_dataset.csv', index=False)
    print("\nSaved updated dataset to data/airline_delay_dataset.csv")

if __name__ == '__main__':
    main()
