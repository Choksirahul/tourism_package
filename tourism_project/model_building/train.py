
import os
import json
import joblib
import pandas as pd
import mlflow
import xgboost as xgb

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score

# Configure MLflow tracking
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Tourism_Package_Prediction")

# Load the training and testing datasets
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv")["ProdTaken"]
ytest = pd.read_csv("ytest.csv")["ProdTaken"]

print("Dataset loaded successfully.")

# Define numerical features
numeric_features = [
    "Age", "NumberOfPersonVisiting", "PreferredPropertyStar",
    "NumberOfTrips", "Passport", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome"
]

# Define categorical features
categorical_features = [
    "CityTier", "Occupation", "Gender",
    "MaritalStatus", "Designation"
]

# Handle class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

print("Class Weight:", class_weight)

# Define numerical preprocessing
numeric_transformer = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Define categorical preprocessing
categorical_transformer = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

# Define preprocessing steps
preprocessor = make_column_transformer(
    (numeric_transformer, numeric_features),
    (categorical_transformer, categorical_features)
)

# Define base XGBoost model
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42,
    eval_metric="logloss",
    n_jobs=1
)

# Define hyperparameter grid
param_grid = {
    "xgbclassifier__n_estimators": [50, 75, 100],
    "xgbclassifier__max_depth": [2, 3, 4],
    "xgbclassifier__colsample_bytree": [0.4, 0.5, 0.6],
    "xgbclassifier__colsample_bylevel": [0.4, 0.5, 0.6],
    "xgbclassifier__learning_rate": [0.01, 0.05, 0.1],
    "xgbclassifier__reg_lambda": [0.4, 0.5, 0.6]
}

# Model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Start MLflow run
with mlflow.start_run():

    # Hyperparameter tuning
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their validation scores
    results = grid_search.cv_results_

    for i in range(len(results["params"])):

        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        # Log each combination as a separate MLflow run
        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    # Log best parameters separately in the main run
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_param("class_weight", class_weight)
    mlflow.log_param("scoring", "f1")
    mlflow.log_param("cv", 5)
    mlflow.log_metric("best_cv_score", grid_search.best_score_)

    # Store and evaluate the best model
    best_model = grid_search.best_estimator_

    print("\nBest Hyperparameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation F1 Score:")
    print(grid_search.best_score_)

    # Define classification threshold
    classification_threshold = 0.5

    mlflow.log_param(
        "classification_threshold", classification_threshold
    )

    # Predict training data
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (
        y_pred_train_proba >= classification_threshold
    ).astype(int)

    # Predict testing data
    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (
        y_pred_test_proba >= classification_threshold
    ).astype(int)

    # Generate classification reports
    train_report = classification_report(
        ytrain, y_pred_train, output_dict=True, zero_division=0
    )

    test_report = classification_report(
        ytest, y_pred_test, output_dict=True, zero_division=0
    )

    # Display training performance
    print("\nTraining Classification Report:")
    print(classification_report(
        ytrain, y_pred_train, zero_division=0
    ))

    # Display testing performance
    print("\nTesting Classification Report:")
    print(classification_report(
        ytest, y_pred_test, zero_division=0
    ))

    # Calculate ROC-AUC scores
    train_auc = roc_auc_score(ytrain, y_pred_train_proba)
    test_auc = roc_auc_score(ytest, y_pred_test_proba)

    print("\nTraining ROC-AUC Score:", train_auc)
    print("Testing ROC-AUC Score:", test_auc)

    # Log training and testing metrics into MLflow
    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "train_roc_auc": train_auc,

        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"],
        "test_roc_auc": test_auc
    })

    print("\nModel training and experiment tracking completed successfully.")

    # Create deployment folder
    os.makedirs("tourism_project/deployment", exist_ok=True)

    # Save the best model along with preprocessing steps
    model_path = "tourism_project/deployment/model.joblib"

    joblib.dump(best_model, model_path)

    # Log the trained model as an MLflow artifact
    mlflow.log_artifact(model_path, artifact_path="model")

    print(f"\nModel saved to {model_path}")

    # Save feature details for the Streamlit application
    schema = {}

    for col in Xtrain.columns:

        if col in categorical_features + ["Passport", "OwnCar"]:
            schema[col] = sorted(Xtrain[col].dropna().unique().tolist())

        else:
            schema[col] = {
                "min": int(Xtrain[col].min()),
                "max": int(Xtrain[col].max()),
                "default": int(Xtrain[col].median())
            }

    schema_path = "tourism_project/deployment/schema.json"

    with open(schema_path, "w") as file:
        json.dump(schema, file, indent=4)

    # Log feature schema as an MLflow artifact
    mlflow.log_artifact(schema_path, artifact_path="model")

    print(f"Feature schema saved to {schema_path}")

    # Verify the saved model
    loaded_model = joblib.load(model_path)

    sample_probability = loaded_model.predict_proba(Xtest.head(1))[0, 1]
    sample_prediction = int(sample_probability >= classification_threshold)

    print("\nSample Prediction:", sample_prediction)
    print("Model loaded and tested successfully.")
    print("Model training and registration completed successfully.")
