import os
import mlflow #type: ignore
from mlflow.tracking import MlflowClient #type: ignore
import pandas as pd

"""
Automated champion model selection for demand forecasting pipeline.
Selects best-performing model from latest versions based on MAE metrics.
"""

# MLflow Setup
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

MODEL_NAMES = [
    "Demand_Forecasting_RF_Model_1",
    "Demand_Forecasting_XGB_Model_1",
    "Demand_Forcasting_LSTM_Model",
]

def select_champion_across_all_models():
    """
    Select exactly one champion model (lowest MAE)
    but only from the *latest version* of each registered model.
    Ensures all version values are strings to avoid MLflow type errors.
    """
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}\n")
    model_data = []

    for model_name in MODEL_NAMES:
        try:
            versions = client.search_model_versions(f"name='{model_name}'")
        except Exception as e:
            print(f"Error fetching {model_name}: {e}")
            continue

        if not versions:
            print(f"No versions found for {model_name}")
            continue

        # Pick latest version only
        latest_v = max(int(v.version) for v in versions)
        v = [v for v in versions if int(v.version) == latest_v][0]
        run_id = v.run_id
        tags = v.tags or {}
        current_champion_tag = tags.get("champion", "false").lower() == "true"

        try:
            metrics = client.get_run(run_id).data.metrics
            mae = metrics.get("test_mae")
        except Exception as e:
            print(f"Could not fetch metrics for {model_name} v{latest_v}: {e}")
            mae = None

        if mae is None:
            print(f"Skipping {model_name} v{latest_v} (no MAE metric)")
            continue

        model_data.append({
            "model_name": model_name,
            "version": str(latest_v),
            "mae": mae,
            "current_champion": current_champion_tag
        })
        print(f"• Collected {model_name} v{latest_v} | MAE={mae:.6f}")

    if not model_data:
        print("\nNo valid MAE metrics found in any latest model versions.")
        return

    df = pd.DataFrame(model_data).sort_values("mae").reset_index(drop=True)

    print("\nLATEST MODEL VERSIONS (RANKED BY MAE)\n")
    for i, row in df.iterrows():
        champ_flag = " [CHAMPION]" if row["current_champion"] else ""
        print(f"{i+1}. {row['model_name']} v{row['version']} | MAE={row['mae']:.6f}{champ_flag}")

    new_champion = df.iloc[0]
    current_champ_df = df[df["current_champion"] == True]

    print("\nCHAMPION SELECTION\n")
    if not current_champ_df.empty:
        curr = current_champ_df.iloc[0]
        print(f"Current Champion: {curr['model_name']} v{curr['version']} | MAE={curr['mae']:.6f}")
        if curr["model_name"] == new_champion["model_name"] and curr["version"] == new_champion["version"]:
            print("Champion unchanged — still best performer.")
            return
        else:
            print(f"New Champion: {new_champion['model_name']} v{new_champion['version']} | MAE={new_champion['mae']:.6f}")
            print(f"  Demoting: {curr['model_name']} v{curr['version']}")
            client.set_model_version_tag(
                name=curr["model_name"],
                version=str(curr["version"]),
                key="champion",
                value="false"
            )
    else:
        print("No current champion — promoting first time.")

    # Promote new champion
    client.set_model_version_tag(
        name=new_champion["model_name"],
        version=str(new_champion["version"]),
        key="champion",
        value="true"
    )

    client.set_registered_model_alias(
        name=new_champion["model_name"],
        alias="champion",
        version=str(new_champion["version"])
    )

    print(f"\nNew Champion: {new_champion['model_name']} v{new_champion['version']}")
    print(f"   MAE={new_champion['mae']:.6f}")
    print(f"   Load with: mlflow.pyfunc.load_model('models:/{new_champion['model_name']}@champion')")

if __name__ == "__main__":
    select_champion_across_all_models()
