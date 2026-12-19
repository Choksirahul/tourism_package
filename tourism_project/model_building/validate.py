
import pandas as pd
import numpy as np

# Load the training and testing datasets
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv")
ytest = pd.read_csv("ytest.csv")

# Check dataset dimensions
print("Dataset Dimensions:")
print("Xtrain:", Xtrain.shape)
print("Xtest:", Xtest.shape)
print("ytrain:", ytrain.shape)
print("ytest:", ytest.shape)

# Check for empty datasets
if Xtrain.empty or Xtest.empty or ytrain.empty or ytest.empty:
    raise ValueError("One or more datasets are empty.")

# Check feature and target row counts
if len(Xtrain) != len(ytrain) or len(Xtest) != len(ytest):
    raise ValueError("Feature and target row counts do not match.")

# Check consistency of training and testing columns
if list(Xtrain.columns) != list(Xtest.columns):
    raise ValueError("Training and testing columns do not match.")

# Check data types
print("\nData Types:")
print(Xtrain.dtypes)

if not Xtrain.dtypes.equals(Xtest.dtypes):
    raise ValueError("Training and testing data types do not match.")

# Check missing values
print("\nMissing Values in Training Data:")
print(Xtrain.isnull().sum())

print("\nMissing Values in Testing Data:")
print(Xtest.isnull().sum())

# Check duplicate records
print("\nDuplicate Training Records:", Xtrain.duplicated().sum())
print("Duplicate Testing Records:", Xtest.duplicated().sum())

# Check numerical features for infinite values
if np.isinf(Xtrain.select_dtypes(include="number")).any().any():
    raise ValueError("Training data contains infinite values.")

if np.isinf(Xtest.select_dtypes(include="number")).any().any():
    raise ValueError("Testing data contains infinite values.")

# Numerical summary to identify anomalies
print("\nNumerical Summary:")
print(Xtrain.describe().T.round(2))

# Categorical summary
print("\nCategorical Summary:")
print(Xtrain.describe(include="object").T)

# Verify Gender correction
print("\nGender Distribution:")
print(Xtrain["Gender"].value_counts())

# Verify Marital Status correction
print("\nMarital Status Distribution:")
print(Xtrain["MaritalStatus"].value_counts())

# Check for inconsistent categorical values
for df in [Xtrain, Xtest]:
    if "Fe Male" in df["Gender"].values:
        raise ValueError("Incorrect Gender category found.")

    if "Unmarried" in df["MaritalStatus"].values:
        raise ValueError("Incorrect Marital Status category found.")

# Check for data leakage
excluded_columns = [
    "CustomerID", "Unnamed: 0", "ProdTaken",
    "TypeofContact", "DurationOfPitch",
    "NumberOfFollowups", "ProductPitched",
    "PitchSatisfactionScore"
]

for col in excluded_columns:
    if col in Xtrain.columns or col in Xtest.columns:
        raise ValueError(f"Unexpected feature found: {col}")

# Validate target variable
if set(ytrain["ProdTaken"]) != {0, 1}:
    raise ValueError("Invalid training target values.")

if set(ytest["ProdTaken"]) != {0, 1}:
    raise ValueError("Invalid testing target values.")

# Check target distribution
print("\nTraining Target Distribution (%):")
print((ytrain["ProdTaken"].value_counts(normalize=True) * 100).round(2))

print("\nTesting Target Distribution (%):")
print((ytest["ProdTaken"].value_counts(normalize=True) * 100).round(2))

print("\nData validation completed successfully.")
