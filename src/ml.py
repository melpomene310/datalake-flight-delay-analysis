import mlflow
import mlflow.sklearn
import polars as pl

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from config import ML_PATH
from logger import get_logger

logger = get_logger("ml", "ml.log")


def train():
    mlflow.set_experiment("flight_delay")

    df = pl.read_delta(f"{ML_PATH}/features").to_pandas()

    mlflow.log_param("gold_table_path", f"{ML_PATH}/features")

    cat_features = ["Operating_Airline", "Month", "season"]
    num_features = ["hour", "day_of_week"]

    # targets
    y_reg = df["ArrDelay"]
    df["is_delayed"] = (df["ArrDelay"] > 20).astype(int)
    y_cls = df["is_delayed"]

    X = df[cat_features + num_features]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", "passthrough", num_features)
    ])

    X_processed = preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out()

    # splits
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_processed, y_reg, test_size=0.2, random_state=42
    )

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_processed, y_cls, test_size=0.2, random_state=42
    )

    # baseline
    baseline_pred = np.full_like(y_test_r, y_train_r.mean())
    baseline_mae = mean_absolute_error(y_test_r, baseline_pred)

    # models
    rf_reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )

    logger.info("Training regression...")
    rf_reg.fit(X_train_r, y_train_r)

    rf_preds = rf_reg.predict(X_test_r)

    rf_mae = mean_absolute_error(y_test_r, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test_r, rf_preds))

    logger.info("Training classification...")
    clf.fit(X_train_c, y_train_c)
    cls_preds = clf.predict(X_test_c)

    acc = accuracy_score(y_test_c, cls_preds)
    f1 = f1_score(y_test_c, cls_preds)

    if mlflow.active_run():
        mlflow.end_run()

    with mlflow.start_run(run_name="flight_delay_mixed"):
        # params
        mlflow.log_param("features", cat_features + num_features)
        mlflow.log_param("encoding", "one_hot")

        # metrics
        mlflow.log_metric("rf_mae", rf_mae)
        mlflow.log_metric("rf_rmse", rf_rmse)
        mlflow.log_metric("baseline_mae", baseline_mae)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        errors = y_test_r - rf_preds

        plt.figure()
        plt.hist(errors, bins=40)
        plt.title("Regression Error Distribution (ArrDelay)")
        plt.xlabel("Prediction Error (minutes)")
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig("regression_error_distribution.png")
        mlflow.log_artifact("regression_error_distribution.png")
        plt.close()

        importances = rf_reg.feature_importances_

        df_imp = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False).head(20)

        plt.figure(figsize=(10, 6))
        plt.barh(df_imp["feature"], df_imp["importance"])
        plt.title("Top Feature Importance (RandomForest)")
        plt.xlabel("Importance")
        plt.gca().invert_yaxis()
        plt.tight_layout()

        plt.savefig("classification_feature_importance.png")
        mlflow.log_artifact("classification_feature_importance.png")
        plt.close()

        # models
        mlflow.sklearn.log_model(rf_reg, "rf_regressor")
        mlflow.sklearn.log_model(clf, "classifier")

    logger.info(f"MAE: {rf_mae}, RMSE: {rf_rmse}")
    logger.info(f"Accuracy: {acc}, F1: {f1}")


if __name__ == "__main__":
    train()