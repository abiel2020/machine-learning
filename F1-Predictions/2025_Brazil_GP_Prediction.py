import fastf1 as f1
import fastf1.plotting
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
#eneable fastf1 caching
fastf1.Cache.enable_cache("fastf1_cache")

# Load 2024 Brazil Grand Prix race data
brazil_2024_race = f1.get_session(2024, 'Brazil', 'R')
brazil_2024_race.load()

laps_2024 = brazil_2024_race.laps[["Driver", "LapTime"]].copy()
laps_2024.dropna( subset=["LapTime"],inplace=True)
laps_2024["LapTime (s1)"] = laps_2024["LapTime"].dt.total_seconds()

# Get the laps of the drivers
results = []

for driver in brazil_2024_race.drivers:
    drv = brazil_2024_race.get_driver(driver)
    laps = brazil_2024_race.laps.pick_driver(driver)
    best_lap = laps.pick_fastest()

    if best_lap is not None:
        lap_time_sec = best_lap['LapTime'].total_seconds()
        results.append([drv['FullName'], round(lap_time_sec, 2)])

qualifying_drivers_2025 = pd.DataFrame(results, columns=["Driver", "Qualifying Lap (sec)"])
qualifying_drivers_2025 = qualifying_drivers_2025.sort_values(by="Qualifying Lap (sec)")

# Mapping of driver names to their abbreviations based on 2024 Brazil GP results
driver_mapping = {
    "Max Verstappen": "VER",           # Pole position - 80.47s
    "Lando Norris": "NOR",             # P2 - 81.52s  
    "Oscar Piastri": "PIA",            # P3 - 81.53s
    "Charles Leclerc": "LEC",          # P4 - 81.63s
    "Pierre Gasly": "GAS",             # P5 - 81.64s
    "George Russell": "RUS",           # P6 - 81.64s
    "Esteban Ocon": "OCO",             # P7 - 81.77s
    "Yuki Tsunoda": "TSU",             # P8 - 81.83s
    "Lewis Hamilton": "HAM",           # P9 - 82.04s
    "Liam Lawson": "LAW",              # P10 - 82.12s
    "Sergio Perez": "PER",             # P11 - 82.14s
    "Fernando Alonso": "ALO",          # P12 - 82.29s
    "Oliver Bearman": "BEA",           # P13 - 82.49s
    "Valtteri Bottas": "BOT",         # P14 - 82.88s
    "Guanyu Zhou": "ZHO",              # P15 - 83.06s
    "Carlos Sainz": "SAI",             # P16 - 84.20s
    "Franco Colapinto": "COL",         # P17 - 84.30s
    "Nico Hulkenberg": "HUL"           # P18 - 83.76s
}

qualifying_drivers_2025["DriverCode"] = qualifying_drivers_2025["Driver"].map(driver_mapping)

merged_data = qualifying_drivers_2025.merge(laps_2024, left_on="DriverCode", right_on="Driver")

print(merged_data)
merged_data = merged_data[["Qualifying Lap (sec)", "LapTime (s1)"]]

# use only Qualifying Lap (sec) as feature
X = merged_data[["Qualifying Lap (sec)"]]  # Keep as DataFrame (2D)
y = merged_data["LapTime (s1)"]  # Series (1D)

if X.shape[0] != y.shape[0]:
    print("Error: X and y have different shapes")
    exit()

print(f"X shape: {X.shape}, y shape: {y.shape}")

#train a Gradient Boosting model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=39)

model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=39)
model.fit(X_train, y_train)

predicted_lap_times = model.predict(qualifying_drivers_2025[["Qualifying Lap (sec)"]])
qualifying_drivers_2025["Predicted Lap Time (sec)"] = predicted_lap_times


qualifying_drivers_2025 = qualifying_drivers_2025.sort_values(by="Predicted Lap Time (sec)")
print("\n 2025 Brazil GP Race Winner Prediction")
print(qualifying_drivers_2025[["Driver", "Predicted Lap Time (sec)"]])

#evaluate the model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae}  seconds")