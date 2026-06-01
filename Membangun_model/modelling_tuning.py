import os
import tqdm
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, cross_val_score, ParameterGrid
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD")

if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
mlflow.set_experiment("House_Pricing_Hyperparameter_Tuning")

def main():
    # 1. Load Data
    print("Memuat dataset hasil preprocessing...")
    df = pd.read_csv("pinhomedataset_preprocessing.csv")

    X = df.drop(['price_in_rp', 'district', 'city', 'certificate', 'furnishing', 'certificate_encoded', 'furnishing_encoded'], axis=1)
    y_log = np.log1p(df['price_in_rp'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42, stratify=df['city_encoded']
    )

    # Hyperparameter Tuning Grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30],
        'min_samples_split': [5, 10, 15],
        'min_samples_leaf': [2, 4, 8],
        'max_features': ['sqrt', 'log2']
    }

    grid = list(ParameterGrid(param_grid))
    best_score = float('-inf')
    best_params = None

    print(f"Memulai Grid Search Manual dengan {len(grid)} kombinasi...")
    for params in tqdm.tqdm(grid, desc="Tuning Progress"):
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        scores = cross_val_score(model, X_train, y_train, scoring='neg_mean_absolute_error', cv=3)
        mean_score = np.mean(scores)
        
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    print(f"\nParameter terbaik: {best_params}")
    
    # Merekam ke MLflow (Manual Logging)
    with mlflow.start_run(run_name="Tuned_RandomForest_Manual_Log"):
        print("\nMelatih model final dan mencatat ke MLflow...")
        best_rf_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
        best_rf_model.fit(X_train, y_train)
        
        # Evaluasi pada data training
        y_train_pred = best_rf_model.predict(X_train)
        
        training_mae = mean_absolute_error(y_train, y_train_pred)
        training_mse = mean_squared_error(y_train, y_train_pred)
        training_rmse = np.sqrt(training_mse)
        training_r2_score = r2_score(y_train, y_train_pred)
        training_score = best_rf_model.score(X_train, y_train)
        
        # Evaluasi pada data testing
        y_test_pred = best_rf_model.predict(X_test)
        
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse)
        test_r2_score = r2_score(y_test, y_test_pred)
        
        mlflow.log_params(best_params)
        mlflow.log_metrics({
            "training_mae": training_mae,
            "training_mse": training_mse,
            "training_rmse": training_rmse,
            "training_r2_score": training_r2_score,
            "training_score": training_score,
            "test_mae": test_mae,
            "test_mse": test_mse,
            "test_rmse": test_rmse,
            "test_r2_score": test_r2_score
        })
        mlflow.sklearn.log_model(best_rf_model, "random_forest_model")
        
        # Artefak Plot Feature Importance
        plt.figure(figsize=(10, 6))
        feat_importances = pd.Series(best_rf_model.feature_importances_, index=X.columns)
        feat_importances.nlargest(10).plot(kind='barh')
        plt.title('Top 10 Feature Importances')
        plot_path = "feature_importance.png"
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        mlflow.log_artifact(plot_path, "evaluation_plots")
        
        # Artefak Folder artifacts
        if os.path.exists("artifacts"):
            mlflow.log_artifacts("artifacts", artifact_path="preprocessing_pipeline")

        print("Berhasil! Seluruh model, metrik, dan artefak telah dikirim ke DagsHub.")

if __name__ == "__main__":
    main()