
# ==========================================
# SMARTFERMENT
# MACHINE LEARNING MODEL TRAINING
# ==========================================

# 1. Import libraries

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# 2. Load the dataset

project_folder = Path(__file__).parent

file_path = project_folder / "data" / "fermentation_data.csv"

data = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# 3. Define target variable

target = "Biomass (g/L)"

# Remove rows where the target is missing
data = data.dropna(subset=[target])

# Convert target to numerical format if needed
data[target] = pd.to_numeric(data[target], errors="coerce")

# Remove rows where target conversion failed
data = data.dropna(subset=[target])

# 4. Select numerical features

numeric_data = data.select_dtypes(include="number")

X = numeric_data.drop(columns=[target])

y = numeric_data[target]

print("\nFeatures selected:")
print(X.columns.tolist())

print("\nTarget variable:", target)

print("Number of observations:", len(X))

# 5. Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

# 6. Create machine learning models

models = {

    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])
}

# 7. Train and evaluate models

results = []

predictions = {}

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict biomass
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print("-" * 30)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# 8. Compare model performance

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# 9. Select the best model based on R2

best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

best_predictions = predictions[best_model_name]

print("\nBest model based on test R2:", best_model_name)

# 10. Plot actual vs predicted biomass

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

minimum = min(y_test.min(), best_predictions.min())

maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Biomass (g/L)")

plt.ylabel("Predicted Biomass (g/L)")

plt.title(f"Actual vs Predicted Biomass - {best_model_name}")

plt.tight_layout()

plt.show()

# 11. Save the best trained model

model_folder = project_folder / "models"

model_folder.mkdir(exist_ok=True)

model_path = model_folder / "best_model.pkl"

joblib.dump(best_model, model_path)

print("\nBest model saved successfully!")

print("Saved location:", model_path)