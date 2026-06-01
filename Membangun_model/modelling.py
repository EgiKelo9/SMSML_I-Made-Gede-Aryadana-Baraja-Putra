import os
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

load_dotenv()

DAGSHUB_URI = os.getenv("MLFLOW_TRACKING_URI")
if DAGSHUB_URI:
    mlflow.set_tracking_uri(DAGSHUB_URI)

def main():
    print("Memuat dataset...")
    df = pd.read_csv("pinhomedataset_preprocessing.csv")

    X = df.drop(['price_in_rp', 'district', 'city', 'certificate', 'furnishing', 'certificate_encoded', 'furnishing_encoded'], axis=1)
    y_log = np.log1p(df['price_in_rp'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42, stratify=df['city_encoded']
    )

    print("Mengaktifkan MLflow Autolog...")
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="Basic_RandomForest_Autolog"):
        print("Melatih model Random Forest (Default)...")
        model = RandomForestRegressor(
            max_depth=30,
            max_features='sqrt',
            min_samples_leaf=2,
            min_samples_split=5,
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        score = model.score(X_test, y_test)
        print(f"R2 Score Test: {score:.4f}")

if __name__ == "__main__":
    main()