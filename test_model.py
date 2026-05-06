import joblib
import numpy as np

model = joblib.load("emg_model.pkl")

# Example input [MAV, RMS, WL, ZC]
sample = np.array([[3041.66,3495.46,265424,24]])

prediction = model.predict(sample)

if prediction[0] == 0:
    print("OPEN")
elif prediction[0] == 1:
    print("CLOSE")
elif prediction[0] == 2:
    print("TIP-TO-TIP")