import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def evaluate_model(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def main():
    df = pd.read_csv("student-por.csv", sep=";")
    df["previous_avg"] = (df["G1"] + df["G2"]) / 2

    X = df.drop(columns=["G3"])
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_cols = X_train.select_dtypes(include="number").columns
    categorical_cols = X_train.select_dtypes(
        include=["str", "object", "category"]
    ).columns

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )

    linear_model = Pipeline(
        [
            ("preprocessing", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    linear_model.fit(X_train, y_train)
    y_pred_linear = linear_model.predict(X_test)
    linear_results = evaluate_model(y_test, y_pred_linear)
    linear_cv = cross_val_score(linear_model, X_train, y_train, cv=5, scoring="r2")

    knn_model = Pipeline(
        [
            ("preprocessing", preprocessor),
            ("model", KNeighborsRegressor(n_neighbors=5)),
        ]
    )
    knn_model.fit(X_train, y_train)
    y_pred_knn = knn_model.predict(X_test)
    knn_results = evaluate_model(y_test, y_pred_knn)
    knn_cv = cross_val_score(knn_model, X_train, y_train, cv=5, scoring="r2")

    tree_model = Pipeline(
        [
            ("preprocessing", preprocessor),
            ("model", DecisionTreeRegressor(max_depth=5, random_state=42)),
        ]
    )
    tree_model.fit(X_train, y_train)
    y_pred_tree = tree_model.predict(X_test)
    tree_results = evaluate_model(y_test, y_pred_tree)
    tree_cv = cross_val_score(tree_model, X_train, y_train, cv=5, scoring="r2")

    comparison = pd.DataFrame([linear_results, knn_results, tree_results])
    comparison.insert(0, "Model", ["Linear Regression", "KNN", "Decision Tree"])
    comparison["CV Mean"] = [linear_cv.mean(), knn_cv.mean(), tree_cv.mean()]
    comparison["CV Std"] = [linear_cv.std(), knn_cv.std(), tree_cv.std()]

    print("Model Comparison:")
    print(comparison.round(4).to_string(index=False))

    predictions = pd.DataFrame(
        {
            "Actual": y_test.values,
            "Linear": y_pred_linear,
            "KNN": y_pred_knn,
            "Tree": y_pred_tree,
        }
    )
    print("\nFirst 10 Test Predictions:")
    print(predictions.round(2).head(10).to_string())

    joblib.dump(linear_model, "model.joblib")
    print("\nSaved best model (Linear Regression Pipeline) to model.joblib")


if __name__ == "__main__":
    main()
