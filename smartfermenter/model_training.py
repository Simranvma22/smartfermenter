
# ==========================================
# SMARTFERMENT
# MACHINE LEARNING MODEL TRAINING
# ==========================================

# 1. IMPORT LIBRARIES

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 2. LOAD DATASET
# ==========================================

project_folder = Path(__file__).parent

file_path = project_folder / "data" / "fermentation_data.csv"

data = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# ==========================================
# 3. DATA PREPARATION
# ==========================================

target = "Biomass (g/L)"

# Convert target into numerical format
data[target] = pd.to_numeric(
    data[target],
    errors="coerce"
)

# Remove observations with missing target values
data = data.dropna(subset=[target])

# Select numerical columns
numeric_data = data.select_dtypes(include="number")

# Separate input features and target
X = numeric_data.drop(columns=[target])

y = numeric_data[target]

feature_names = X.columns.tolist()

print("\nSelected features:")
print(feature_names)

print("\nTarget variable:", target)

print("Number of observations:", len(X))
print("Number of features:", len(feature_names))


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))


# ==========================================
# 5. CREATE MACHINE LEARNING MODELS
# ==========================================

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


# ==========================================
# 6. CROSS-VALIDATION AND MODEL EVALUATION
# ==========================================

results = []

predictions = {}

trained_models = {}

for name, model in models.items():

    print(f"\nEvaluating {name}...")
    print("-" * 40)

    # CROSS-VALIDATION
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error"
    )

    # Convert negative RMSE into positive values
    cv_rmse = -cv_scores

    # Calculate average cross-validation RMSE
    mean_cv_rmse = cv_rmse.mean()

    # Train model on complete training dataset
    model.fit(X_train, y_train)

    trained_models[name] = model

    # Predictions on training and testing datasets
    train_pred = model.predict(X_train)

    test_pred = model.predict(X_test)

    predictions[name] = test_pred

    # TRAINING METRICS
    train_mae = mean_absolute_error(
        y_train,
        train_pred
    )

    train_rmse = np.sqrt(
        mean_squared_error(y_train, train_pred)
    )

    train_r2 = r2_score(y_train, train_pred)

    # TESTING METRICS
    test_mae = mean_absolute_error(
        y_test,
        test_pred
    )

    test_rmse = np.sqrt(
        mean_squared_error(y_test, test_pred)
    )

    test_r2 = r2_score(y_test, test_pred)

    # STORE RESULTS
    results.append({

        "Model": name,

        "CV_RMSE": mean_cv_rmse,

        "Train_MAE": train_mae,
        "Test_MAE": test_mae,

        "Train_RMSE": train_rmse,
        "Test_RMSE": test_rmse,

        "Train_R2": train_r2,
        "Test_R2": test_r2

    })

    print("Mean CV RMSE:", round(mean_cv_rmse, 4))

    print("Training RMSE:", round(train_rmse, 4))

    print("Testing RMSE:", round(test_rmse, 4))

    print("Testing R2:", round(test_r2, 4))


# ==========================================
# 7. COMPARE ALL MODELS
# ==========================================

results_df = pd.DataFrame(results)

# Lower cross-validation RMSE is better
results_df = results_df.sort_values(
    by="CV_RMSE",
    ascending=True
)

print("\nFINAL MODEL COMPARISON")

print(results_df.to_string(index=False))


# ==========================================
# 8. SELECT THE BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_predictions = predictions[best_model_name]

print("\nSelected model based on lowest CV RMSE:")

print(best_model_name)

print("\nFINAL TEST PERFORMANCE")

print("MAE:", round(
    mean_absolute_error(y_test, best_predictions), 4
))

print("RMSE:", round(
    np.sqrt(mean_squared_error(y_test, best_predictions)), 4
))

print("R2:", round(
    r2_score(y_test, best_predictions), 4
))


# ==========================================
# 9. ACTUAL VS PREDICTED BIOMASS
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Biomass (g/L)")

plt.ylabel("Predicted Biomass (g/L)")

plt.title(
    f"Actual vs Predicted Biomass - {best_model_name}"
)

plt.tight_layout()

plt.show()


# ==========================================
# 10. RESIDUAL ANALYSIS
# ==========================================

residuals = y_test - best_predictions

plt.figure(figsize=(8, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.7
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Biomass (g/L)")

plt.ylabel("Residuals (g/L)")

plt.title("Residual Plot")

plt.tight_layout()

plt.show()


# ==========================================
# 11. SAVE THE SELECTED MODEL
# ==========================================

model_folder = project_folder / "models"

model_folder.mkdir(exist_ok=True)

model_path = model_folder / "best_model.pkl"

joblib.dump(best_model, model_path)

print("\nSelected model saved successfully!")

print("Selected model:", best_model_name)

print("Saved location:", model_path)


# ==========================================
# END OF SMARTFERMENT MODEL TRAINING
# ==========================================
