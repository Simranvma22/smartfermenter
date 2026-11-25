import pandas as pd
from pathlib import Path

# Get the location of this Python file
project_folder = Path(__file__).parent

# Load the CSV file
file_path = project_folder / "data" / "fermentation_data.csv"

data = pd.read_csv(file_path)

# Step 3: Display first five rows
print("FIRST FIVE ROWS")
print(data.head())

# Step 4: Check dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# Step 5: Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Step 6: Check data types and missing values
print("\nDATASET INFORMATION")
data.info()

# Step 7: Count missing values
print("\nMISSING VALUES")
print(data.isnull().sum())
