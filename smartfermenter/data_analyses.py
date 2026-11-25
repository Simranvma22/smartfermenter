import pandas as pd
from pathlib import Path

project_folder = Path(__file__).parent
file_path = project_folder/"data"/"fermentation_data.csv"

data = pd.read_csv(file_path)
print("statistical summary")
print(data.describe())

print("\nmedian value")
print(data.median(numeric_only=True))

print("\ndata type")
print(data.dtypes)


import matplotlib.pyplot as plt

# Select numerical columns
numeric_data = data.select_dtypes(include="number")

# Create histograms
numeric_data.hist(figsize=(14, 10), bins=15)

plt.suptitle("Distribution of Fermentation Parameters")
plt.tight_layout()
plt.show()



# Calculate correlation
correlation = numeric_data.corr()

print("CORRELATION WITH OTHER VARIABLES")
print(correlation)

# Visualise correlation
plt.figure(figsize=(12, 8))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Fermentation Parameter Correlation")
plt.tight_layout()
plt.show()



# Find correlation with biomass
biomass_correlation = data.corr(numeric_only=True)["Biomass (g/L)"]

# Sort from highest to lowest
biomass_correlation = biomass_correlation.sort_values(ascending=False)

print("\nCORRELATION WITH BIOMASS")
print(biomass_correlation)



import matplotlib.pyplot as plt

# Biomass vs fermentation time
plt.scatter(data["Time (h)"], data["Biomass (g/L)"])
plt.xlabel("Fermentation Time (h)")
plt.ylabel("Biomass (g/L)")
plt.title("Time vs Biomass")
plt.show()

# Biomass vs temperature
plt.scatter(data["Temperature (°C)"], data["Biomass (g/L)"])
plt.xlabel("Temperature (°C)")
plt.ylabel("Biomass (g/L)")
plt.title("Temperature vs Biomass")
plt.show()

# Biomass vs pH
plt.scatter(data["pH"], data["Biomass (g/L)"])
plt.xlabel("pH")
plt.ylabel("Biomass (g/L)")
plt.title("pH vs Biomass")
plt.show()
