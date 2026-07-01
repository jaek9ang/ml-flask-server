import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor


data = pd.read_csv("../train.csv")

X = data[["temp", "humidity"]]
y = data["count"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
)

model.fit(X, y)

joblib.dump(model, "bike_model2.pkl")
print("saved: bike_model2.pkl")
