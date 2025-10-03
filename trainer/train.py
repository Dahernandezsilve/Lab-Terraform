import argparse
import os
import joblib
import pandas as pd
import seaborn as sns
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score

set_config(display="diagram")

numericFeatures = ["age", "fare", "sibsp", "parch"]
categoricalFeatures = ["sex", "embarked", "pclass"]
targetCol = "survived"

def load_data(csv_path: str | None):
    if csv_path and os.path.exists(csv_path):
        print(f"[trainer] Leyendo CSV desde {csv_path}")
        return pd.read_csv(csv_path)
    print("[trainer] CSV no encontrado; usando seaborn.load_dataset('titanic')")
    return sns.load_dataset("titanic")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="/data/titanic.csv")
    parser.add_argument("--model", type=str, default="/data/titanic_pipeline.joblib")
    parser.add_argument("--results", type=str, default="/data/grid_results.csv")
    args = parser.parse_args()

    df = load_data(args.csv)
    X = df[numericFeatures + categoricalFeatures]
    y = df[targetCol]

    numericPipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categoricalPipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numerical", numericPipeline, numericFeatures),
        ("categorical", categoricalPipeline, categoricalFeatures),
    ])

    XTrain, XTest, yTrain, yTest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    Xt_sample = preprocess.fit_transform(XTrain)
    n_features_out = Xt_sample.shape[1]

    mlPipeline = Pipeline([
        ("preprocessor", preprocess),
        ("svd", TruncatedSVD(random_state=0)),
        ("clf", LogisticRegression(max_iter=10000, random_state=0))
    ])

    candidate_svd = [5, 8, 10, 12, 15, 20, 30, 50]
    svd_valid = [c for c in candidate_svd if c < n_features_out]
    if not svd_valid:
        svd_valid = [max(2, n_features_out - 1)]

    paramGrid = {
        "svd__n_components": svd_valid,
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__solver": ["lbfgs", "newton-cg"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=mlPipeline,
        param_grid=paramGrid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    grid.fit(XTrain, yTrain)

    print("Mejores hiperparámetros:", grid.best_params_)
    print(f"CV best_score (accuracy): {grid.best_score_:.3f}")

    results = pd.DataFrame(grid.cv_results_).sort_values(
        by="mean_test_score", ascending=False
    )
    print("\nTop combinaciones por mean_test_score:")
    print(results[["mean_test_score", "std_test_score", "mean_train_score", "params"]].head(15))

    results.to_csv(args.results, index=False)
    print(f"[trainer] Resultados guardados en: {args.results}")

    bestModel = grid.best_estimator_
    yPred = bestModel.predict(XTest)
    acc = accuracy_score(yTest, yPred)
    print(f"[trainer] Accuracy en test: {acc:.3f}")

    joblib.dump(bestModel, args.model)
    print(f"[trainer] Modelo guardado en: {args.model}")

if __name__ == "__main__":
    main()
