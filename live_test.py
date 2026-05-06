import serial
import joblib
import pandas as pd
import time

model = joblib.load("emg_model.pkl")

ser = serial.Serial("COM6", 115200, timeout=1)
time.sleep(2)

print("Live EMG Prediction Started...")

while True:
    try:
        line = ser.readline().decode("utf-8").strip()

        if not line:
            continue

        print("RAW:", line)

        values = line.split(",")

        if len(values) < 4:
            continue

        mav = float(values[0])
        rms = float(values[1])
        wl  = float(values[2])
        zc  = float(values[3])

        features = pd.DataFrame(
            [[mav, rms, wl, zc]],
            columns=["MAV", "RMS", "WL", "ZC"]
        )

        prediction = model.predict(features)

        print("Prediction:", prediction[0])
        print("----------------------------------")

    except Exception as e:
        print("Error:", e)
