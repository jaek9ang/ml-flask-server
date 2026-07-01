import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


data = pd.read_csv("../train.csv")
data = data.head(3000)

X = data[["temp", "humidity"]]
y = data["count"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
)

model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"test score: {score:.4f}")

joblib.dump(model, "bike_model.pkl")
print("saved: bike_model.pkl")
