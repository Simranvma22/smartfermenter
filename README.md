# SmartFerment 🚀
### Machine Learning-Based Fermentation Analysis and Biomass Prediction
## 🚀 Live Demo

Try SmartFerment here:

**[Open SmartFerment Web App](https://smartfermenter-wd7q5zikeyb3g2sjmh8okf.streamlit.app/)**

The application allows users to enter fermentation parameters and obtain a machine-learning-based biomass prediction.

## 📌 Project Overview

SmartFerment is a biotechnology and machine learning project designed to analyse fermentation data and predict biomass production using historical fermentation parameters.

The project combines bioprocess engineering concepts, data analysis, and machine learning to explore how fermentation conditions relate to biomass production.

It also provides an interactive web application built with Streamlit, where users can enter fermentation parameters and obtain a predicted biomass value.

## 🎯 Objectives

- Analyse historical fermentation data.
- Understand relationships between fermentation parameters and biomass production.
- Apply machine learning regression algorithms to predict biomass.
- Compare different models using appropriate evaluation metrics.
- Develop an interactive biomass prediction application.

## 🧬 Biotechnology Background

Fermentation is an important bioprocess used in industries such as pharmaceuticals, food production, and biotechnology.

Biomass production can be influenced by several factors, including:

- Temperature
- pH
- Fermentation time
- Nutrient availability
- Other process parameters available in the dataset

Understanding these relationships can help in analysing and evaluating fermentation processes.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Models

Three regression models are implemented and compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

### Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- 5-Fold Cross-Validation

The selected model is chosen based on the lowest average cross-validation RMSE.

### Current Model Results

Best selected model: **Random Forest Regressor**

| Metric | Result |
|---|---:|
| Test MAE | 0.5528 |
| Test RMSE | 0.8182 |
| Test R² | 0.9265 |

*These are results from the current dataset and train-test split. Performance on independent fermentation experiments may differ.*

## 📊 Application Features

- Interactive fermentation parameter inputs.
- Biomass prediction using the trained model.
- Input-range warnings.
- User-friendly Streamlit interface.

## 📁 Project Structure

```text
smartfermenter/
│
├── data/
│   └── fermentation_data.csv
│
├── models/
│   └── best_model.pkl
│
├── notebooks/
│
├── app.py
├── model_training.py
├── data_analyses.py
├── explore_data.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Enter the project directory

```bash
cd smartfermenter
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

### 5. Train the model again (optional)

```bash
python model_training.py
```

Run model training before launching the application if the saved model is not available.

## 🔮 Future Scope

- Integration with real-time fermentation sensors.
- Monitoring of pH, temperature and dissolved oxygen.
- Collection of experimental fermentation data.
- Model improvement using larger and more diverse datasets.
- Further exploration of process optimisation.

## ⚠️ Limitations

- Predictions are based on historical dataset observations.
- The model has not yet been validated using independent experimental fermentation runs.
- This is currently a dataset-based prediction prototype, not a live sensor-based monitoring system.
- Model predictions should not be treated as experimentally validated process recommendations.

## 👩‍💻 Author

Biotechnology Undergraduate Student

**Project:** SmartFerment  
**Domain:** Biotechnology | Bioprocess Engineering | Data Science | Machine Learning

## Dataset and Attribution

The fermentation dataset used in this project is based on:

Pensupa, N., Treebuppachartsakul, T., and Pechprasarn, S. (2023).
Machine Learning Models Using Data Mining for Biomass
Production from Yarrowia lipolytica Fermentation.
Fermentation, 9(3), 239.

https://doi.org/10.3390/fermentation9030239

The dataset was originally compiled from 15 research publications.
All credit for the original experimental data belongs to the
respective researchers and source publications.
