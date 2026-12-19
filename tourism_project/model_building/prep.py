
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the raw dataset
df = pd.read_csv("tourism_project/data/tourism.csv")

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Correct inconsistent Gender values
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

# Merge Unmarried with Single
df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")

# Remove unnecessary columns and prevent data leakage
df.drop(columns=[
    "Unnamed: 0",
    "CustomerID",
    "TypeofContact",
    "DurationOfPitch",
    "NumberOfFollowups",
    "ProductPitched",
    "PitchSatisfactionScore"
], inplace=True, errors="ignore")

# NOTE: Categorical features are intentionally kept as raw strings.
# OneHotEncoder will handle them inside the training pipeline.
# This ensures consistency between model training and Streamlit predictions.

# Separate independent and dependent variables
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y maintains the target class distribution across both splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save training and testing datasets
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")

# Display dataset dimensions
print("Xtrain shape:", Xtrain.shape)
print("Xtest shape:", Xtest.shape)
print("ytrain shape:", ytrain.shape)
print("ytest shape:", ytest.shape)

# Verify corrected categorical values
print("Gender values:", sorted(X["Gender"].unique()))
print("Marital Status values:", sorted(X["MaritalStatus"].unique()))
