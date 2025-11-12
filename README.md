# **Self-Healing Machine Learning Pipeline with Anomaly Detection and Autonomous Remediation**

|         Name        | Student number |
|---------------------|----------------|
| Stephan Delport     | 24710083       |
| Arlo Steyn          | 24713848       |
| Andre van der Merwe | 24923273       |

This project implements a cloud-agnostic, self-healing machine learning (ML) pipeline designed for retail time series forecasting. The pipeline automatically detects anomalies through data drift, concept drift, and autoencoder-based strategies, and performs autonomous remediation via model retraining. It integrates tools like MLflow for experiment tracking, Apache Airflow for workflow orchestration, Docker for containerisation, and Prisma for database management to ensure automation, reproducibility, and transparency.

Key features include:
- **Anomaly Detection:** Monitors for data drift (using PSI and KS tests), concept drift (via MAE comparisons and KS tests), and autoencoders with LIME for explainability.
- **Autonomous Remediation:** Triggers retraining of models (LSTM, Random Forest, XGBoost) when anomalies are detected, employing a champion-challenger strategy to select the best-performing model.
- **Deployment:** Supports CI/CD via Azure DevOps for production, with manual Docker setup for local development/testing.
- **Experiments:** Includes a weak learner injection to validate concept drift detection.

## Prerequisites

Before setting up the environment, the reader must ensure that they have:
- A Linux-based system (Ubuntu recommended for the provided commands).
- Administrative access (sudo privileges).
- Basic knowledge of Docker, Airflow, and Python virtual environments.
- The project repository cloned to your local machine.
- At least 8GB RAM and sufficient disk space for Docker images and containers.

If running on Windows or macOS, use Docker Desktop and adjust commands accordingly (e.g., omit `sudo`).

## Start up the environment

**Azure DevOps CI/CD Setup:** In the actual project implementation, Azure DevOps handled continuous integration and deployment, automatically building Docker images, setting up the complete environment, and orchestrating the pipeline components. This ensured consistent, reproducible deployments across different environments.

**Manual Docker Environment Setup:** If the reader wants to set up the Docker environment manually for development or testing purposes, follow these steps. This setup creates a local environment with Airflow, MLflow, Prisma, and supporting services.

1. **Install Docker** using the following commands in the Linux terminal (for Ubuntu, adapt for other distributions):
```sh
sudo apt update
sudo apt install -y apt-transport-https ca-certificates curl software-properties-common

curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] \
  https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io

sudo systemctl enable docker
sudo systemctl start docker
```

2. **Create the logs directory:** Navigate to the $\texttt{airflow-docker}$ directory and create a $\texttt{logs}$ directory and a $\texttt{mlruns}$ directory using (all further commands in this subsection should be executed in the $\texttt{airflow-docker}$ directory). This directory stores Airflow logs for debugging:
```sh
cd airflow-docker
mkdir logs
mkdir mlruns
```

3. **Build Docker images:** Create the Docker images using the $\texttt{requirements.txt}$ file by executing the Makefile target. This builds custom images with Python dependencies for ML models and tools:
```sh
make image
```

4. **Set permissions:** To ensure proper access permissions for all project components, execute the bruteforce permissions script. This fixes any ownership issues in shared volumes:
```sh
make bruteforce_permsissions
```

5. **Database setup:** The Prisma databases will be automatically initialised when the containers start. The database schema and initial setup are handled through Prisma migrations included in the Docker configuration. No manual SQL execution is required.

6. **Start the environment:** Launch all services using the Makefile. This spins up containers for Airflow, MLflow, Prisma (PostgreSQL), and any supporting services:
```sh
make up
```

**Note on potential startup issue:** The initial `make up` command may fail to fully create the Apache Airflow environment because the user database (including the default admin user) is established only after the initial container setup. To track and resolve this:
- Run `make up` as above.
- Monitor progress with the `make status` command (see step 7 below), which will eventually show an error or failed state.
- As soon as the `make status` command indicates a failure, execute the following command to restart the Docker environment:
```sh
make restart
```
- Then, monitor the progress again with the `make status` command until the Airflow container reaches a healthy state. This restart allows the database initialisation to complete properly.

7. **Monitor container status:** Track the creation and status of Docker containers using the Makefile or directly with Docker commands. Wait for all containers to reach a healthy state:
```sh
make status
```

Alternatively, use `docker ps` to list running containers.

8. **Access services:** After waiting a few minutes for all containers to initialise (typically 2-5 minutes), the following services will be available via your browser or API clients:
- [MLFlow http://0.0.0.0:5001/](http://0.0.0.0:5001/) - For experiment tracking, model registry, and viewing logged metrics/artifacts.
- [Airflow http://0.0.0.0:8080/](http://0.0.0.0:8080/) - For workflow orchestration, DAG monitoring, and task logs.
- [Prisma http://0.0.0.0:5555/](http://0.0.0.0:5555/) - For database management, schema introspection, and querying data (e.g., predictions, anomalies).

9. **Stop the environment:** To shut down all services cleanly, stopping containers and removing temporary volumes, execute:
```sh
make down
```

## How to run the application

### Airflow Credentials:
- Username: admin
- Password: admin

### Initial Setup Process:

1. After starting the environment, access [Airflow http://0.0.0.0:8080/](http://0.0.0.0:8080/)
2. Log in with the credentials above
3. Open Airflow and unpause the dags you need.
4. Upload data to the database with upload_sales_data (uploads all the data)
5. Run purge_after_cutoff to remove data after a set date, the date can be changed in scripts/purge_after_cutoff.py.
6. Run the different training dags to establish the baseline models.
7. To test the pipeline run upload_sales_data_incremental (loops day-by-day until cutoff, triggers inference and monitoring and remediation cycle)


## Airflow DAGs — what each one does
- upload_sales_data - Bulk upload from airflow-data/sales_data.csv into RetailData
- upload_sales_data_incremental - Incremental uploader that remembers the last uploaded day and loops until a cutoff. After each upload it triggers master_inference_pipeline and MASTER_TAR_DAG, then loops again.
- master_inference_pipeline - Selects the MLflow champion (tag champion=true), detects model type (RF/XGB/LSTM), runs the correct inference script, prints a summary and evaluates the run.
- MASTER_TAR_DAG — Runs tests for drift/anomalies and retrains when needed.
- train_rf_sales_model / train_xgb_sales_model / train_lstm_sales_model - Trains the respective models and logs results to MLflow.
- infer_mlflow_model_range_db - Run inference from Postgres for a chosen registered model/version on all data after the model was trained. Saves results locally.
- export_mlflow_metrics - Exports MLflow metrics for all models/runs into /opt/airflow/data/mlflow for plotting.
- purge_after_cutoff - Deletes rows after a fixed cutoff date for experiments
- delete_table_records_dag - Deletes all rows from a specified Postgres table


## How to run the experiments

### Weak Learner Experiment

This experiment tests the pipeline's ability to detect and recover from concept drift by injecting a deliberately underperforming "weak learner" model (a Random Forest with poor hyperparameters) and validating detection metrics.

To run it, navigate to the $\texttt{experiments}$ directory from the project root using the following command:
```sh
cd experiments
```

The reader should then create a new directory within the $\texttt{experiments}$ directory with the name of $\texttt{models}$ using the following command:
```sh
mkdir models
```

Pull champion models from MLflow (registered as "RetailForecastChampion") for these dates (find versions by log date in UI) and add them all to the $\texttt{models}$ directory:
- 2023-06-01 $\rightarrow$ model2023-06-01.pkl
- 2023-07-01 $\rightarrow$ model2023-07-01.pkl
- 2023-09-24 $\rightarrow$ model2023-09-24.pkl
- 2023-11-08 $\rightarrow$ model2023-11-08.pkl

Next, the reader has to create a virtual environment to isolate dependencies using the following command:
```sh
python3 -m venv exp_env
```

Activate the virtual environment using the following command:
```sh
source exp_env/bin/activate
```

Install the requirements using the provided $\texttt{requirements.txt}$ file using the following command:
```sh
pip install -r requirements.txt
```

Then the reader needs to navigate to the $\texttt{weak\_learner}$ directory using the following command:
```sh
cd weak_learner
```

Execute the weak learner script using the command:
```sh
python3 weak_learner.py
```

The weak learner experiment will return:
- Baseline MAE (e.g., 11.012, established over the initial 7-day evaluation period)
- Most recent MAE (e.g., 18.902, showing degradation after injecting the weak model)
- KS test p-value (e.g., 0.0474; values < 0.05 confirm significant concept drift, triggering remediation)

Deactivate the virtual environment when done using the following command:
```sh
deactivate
```

### Pipeline experiment

Upload the data with upload_sales_data and remove data after a selected date with purge_after_cutoff. Train all models individually to establish the baseline models. Run the upload_sales_data_incremental dag.