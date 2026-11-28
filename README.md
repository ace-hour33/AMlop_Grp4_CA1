# AIMLOPS CA1 - Group 4

## Deployment of MLFlow Tracking Server

Here is the process of deploying the MLFlow Tracking Server from Workshop 3 on Brightspace.
On AWS Academy Learner Lab:
1. Elastic Beanstalk > Create environment.
2. Application and environment name: `mlflow-aws-eb`.
3. Platform: Docker (running on 64bit Amazon Linux 2023).
4. Application code: Local file > `mlflow-eb.zip`.
5. Service access: service role `LabRole`, EC2 instance profile `LabInstanceProfile`, leaving EC2 key pair blank.
6. Infrastructure: single instance, instance type `t3.medium` only.
7. Create the environment.

## Robust MLflow Architecture

The original MLflow server created above (`mlflow/mlflow-eb.zip`) kept its backend store in SQLite (`/mlflow/mlflow.db`) and its artifacts in a local folder (`/mlflow/artifacts`), both inside the Docker container.

The limitations below and the AWS alternatives were explored in one conversation with Claude on the web: [Link](https://claude.ai/share/55f815e6-100f-4483-bba5-d187a11cb87a). A local copy of the conversation is in [docs/GenAI_RobustMLFlow_Conversation.html](docs/GenAI_RobustMLFlow_Conversation.html).

### Limitations of the original setup

**Data loss**
- The SQLite file and artifact folder live inside the container. Everything in them is wiped when a redeployment recreates the container, or when Elastic Beanstalk replaces the instance (rebuilds, platform updates, or instance failures).
- There are no backups. Registered models point to artifact files on the same disk. If that disk is lost, `models:/...@champion` points to nothing.

**Learner Lab constraints**
- Services only run while the account owner's lab session is active. Teammates can only log during that time, and only the owner can restart, redeploy or read logs.
- Resetting the lab or running out of budget deletes every resource in the account.

**Concurrency and scaling**
- SQLite allows only one writer at a time. When several team members log at once, logging can fail with `database is locked`.
- All data sits on one instance with no failover. If the instance fails, the server is down until Elastic Beanstalk replaces it, and the data is lost with it.

**Storage and deployment**
- The nginx proxy in front of Elastic Beanstalk rejects uploads over 1 MB by default (`413 Request Entity Too Large`), so larger model files fail to log.
- The operating system, Docker images, database and model files share one disk. If it fills up, the database and the server stop working.
- The MLflow version isn't pinned, so each deployment installs the newest release and deployments aren't reproducible.

**Security**
- The server is open to the internet over plain HTTP with no login. Anyone with the URL can view or delete runs, or move the champion alias.
- Without a login, any MLflow flaw that doesn't need authentication is open to anyone on the internet. For example, attackers began scanning for MLflow servers exposed to the internet within hours of CVE-2026-64849 being disclosed, looking for cloud credentials. It was fixed in MLflow 3.15.0, and our server runs 3.18.0, which isn't affected.

### Chosen design

**Backend store: a separate database on the existing RDS MySQL instance**

The server now stores experiments, runs, metrics and the model registry in a new `mlflow` database on the RDS MySQL instance that already holds the application data. It connects as an `mlflow` user that can only access that database.

- MySQL handles several team members logging at the same time, which SQLite can't.
- The data lives outside the container and is covered by RDS automated backups, so redeploys and instance replacements don't lose runs or registered models.
- Reusing the existing instance uses less of the Learner Lab budget than creating a second one. Running out of budget deletes every resource in the account.
- The database uses the `utf8mb4_bin` collation, so names are case-sensitive. MySQL's default collation would treat parameters like `lr` and `LR` as duplicates, and MLflow would fail to save them.
- The `mlflow` user can't read or change the application's tables.

**Artifact store: S3, through the MLflow server**

Model files, plots and other artifacts are stored in an S3 bucket. Clients upload them through the MLflow server, which writes to S3 using the instance's role (`LabInstanceProfile`). Nobody needs AWS access keys, which in Learner Lab are temporary anyway.

**Server changes (`mlflow/mlflow-rds-s3.zip`)**

- MLflow pinned to 3.18.0, with PyMySQL 1.2.4, cryptography 50.0.2 and boto3 1.44.11. A newer MLflow refuses to start until `mlflow db upgrade` has been run against the database, so an unpinned redeploy could take the server down. 3.18.0 also includes the fix for CVE-2026-64849.
- The connection to RDS is encrypted (TLS). The image downloads AWS's RDS certificate bundle and `MLFLOW_MYSQL_SSL_CA` points MLflow at it so the server can verify RDS over TLS.
- The store locations and the database password come from Elastic Beanstalk environment properties.
- The nginx upload limit is raised from Elastic Beanstalk's default of 1 MB to 1 GB (`.platform/nginx/conf.d/client_max_body_size.conf`) so models over 1 MB can be logged.
- Allowed hosts and CORS origins are set to our domain instead of `*`, so other websites open in a teammate's browser can't send requests to the server.
- The server runs as a non-root user inside the container.
- The database connection pool is kept small (2 connections, up to 3 extra under heavy load) so MLflow doesn't use up connections the application needs.

**Alternatives we rejected**

- A new RDS PostgreSQL instance: it works the same for MLflow but we already had a MySQL instance.
- Moving the SQLite file to EFS: it keeps SQLite's one-writer limit, and SQLite's file locking is unreliable on network file systems.
- Limiting port 80 (the MLflow UI) to our IP addresses: we work from home and school, so our IP addresses change.
- Limiting port 3306 on the RDS security group to the Elastic Beanstalk security group: RDS and Elastic Beanstalk are in different VPCs, so one group can't reference the other. The server reaches RDS through its public endpoint instead, so the rule allows `0.0.0.0/0`.

### Deploying the robust server

1. **Create the database and user:** Connect to the RDS instance as the master user (for example with MySQL Workbench) and run:
   ```sql
   CREATE DATABASE mlflow CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
   CREATE USER 'mlflow'@'%' IDENTIFIED BY '<password>';
   GRANT ALL PRIVILEGES ON mlflow.* TO 'mlflow'@'%';
   ```
2. **Allow MLflow to create its triggers:** MLflow's first start fails with MySQL error 1419 because binary logging is on and RDS gives no user the SUPER privilege, it also needs to set up database tables and triggers. To fix it:
   1. RDS -> Parameter groups -> Create parameter group: MySQL Community, family `mysql8.4`, name `mlflow-mysql84`.
   2. Edit the group and set `log_bin_trust_function_creators` to `1`.
   3. RDS -> Databases -> the instance -> Modify -> DB parameter group: `mlflow-mysql84` -> Apply immediately.
   4. Reboot the instance.
3. **Create the S3 bucket:** In `us-east-1` with Block all public access on. No bucket policy is needed, because the server reaches S3 through `LabInstanceProfile`.
4. **Open port 3306 on the RDS security group:** Our RDS instance and Elastic Beanstalk environment are in different VPCs, so the server connects to RDS's public endpoint and the security group can't reference the Elastic Beanstalk one. Add an inbound rule: type MYSQL/Aurora (3306), source `0.0.0.0/0`.
5. **Create or update the Elastic Beanstalk environment:** Follow [Deployment of MLFlow Tracking Server](#deployment-of-mlflow-tracking-server) above, but upload `mlflow/mlflow-rds-s3.zip`, and add the environment properties below in the "Configure updates, monitoring, and logging" step.

#### Environment properties

| Name | Value |
| --- | --- |
| `MLFLOW_BACKEND_STORE_URI` | `mysql+pymysql://mlflow:<password>@<rds-endpoint>:3306/mlflow` |
| `MLFLOW_ARTIFACTS_DESTINATION` | `s3://<bucket>/mlflow-artifacts` |
| `MLFLOW_SERVER_ALLOWED_HOSTS` | The environment's domain, without `http://` |
| `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS` | `http://` followed by the environment's domain, without a trailing slash |
| `AWS_DEFAULT_REGION` | `us-east-1` |

#### Files

| File | Contents |
| --- | --- |
| `mlflow/mlflow-eb.zip` | The original server kept for comparison. |
| `mlflow/mlflow-rds-s3.zip` | The current server using RDS MySQL and S3. |

### Summary of changes

| Service | What changed |
| --- | --- |
| Amazon RDS (MySQL 8.4) | New `mlflow` database (`utf8mb4_bin`) and an `mlflow` user that can only access it, on the existing instance. This is our backend store for experiments, runs, metrics and the model registry. New parameter group `mlflow-mysql84` with `log_bin_trust_function_creators = 1`, so MLflow can create its triggers. |
| RDS security group | Opened inbound port 3306 to `0.0.0.0/0`. RDS and Elastic Beanstalk are in different VPCs, so the server reaches RDS through its public endpoint and can't be allowed by security group. |
| Amazon S3 | New bucket with Block Public Access on as the artifact store, reached through the MLflow server. |
| Elastic Beanstalk | New application version `mlflow-rds-s3.zip`: MLflow pinned to 3.18.0, PyMySQL, cryptography and boto3 added, store locations read from environment properties, non-root user, 1 worker with GenAI background jobs off, nginx upload limit raised to 1 GB. |

## Configuration

Database and MLflow settings are read from a `.env` file in the repository root, so they can be changed without editing code.

Copy the `.env.example` to `.env` and fill in your own values. It is git-ignored, so it shouldn't be committed.

| Variable | Description |
| --- | --- |
| `DB_HOST` | RDS MySQL endpoint |
| `DB_PORT` | MySQL port (default `3306`) |
| `DB_USER` | Database username |
| `DB_PASSWORD` | Database password |
| `DB_NAME` | Database name |
| `MLFLOW_TRACKING_URI` | MLflow tracking server URL: the Elastic Beanstalk environment's URL (without the port) |
| `MLFLOW_EXPERIMENT_NAME` | MLflow experiment the training runs are logged to (default `spbuy-fraud-detection`) |

## Automated ETL Pipeline

The ETL pipeline automatically retrieves incoming customer,
order and fraud label datasets through CSV URLs.

### Setup

Create a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required dependency:

```powershell
python -m pip install pandas
```

### Usage

Run the following command from the repository root:

```powershell
python -m Pipeline.pipeline --customers "CUSTOMERS_URL" --orders "ORDERS_URL" --labels "LABELS_URL" --batch "test"
```

Replace the placeholders with the corresponding CSV URLs.

The `--batch` option is optional. It labels MLflow runs for easier filtering. If omitted, the pipeline derives a label from the orders filename. Every run receives a unique timestamp.

To view available command-line arguments:

```powershell
python -m Pipeline.pipeline --help
```

### Current Functionality

- Retrieve CSV files through HTTP/HTTPS.
- Validate the expected dataset columns.
- Preserve identifiers and country codes as strings.
- Report the number of records retrieved.

### Implemented Functionality

- Shared data cleaning and transformation.
- Automated loading into AWS RDS MySQL.
- Database transaction and failure handling.
- Automated model retraining.
- Automated MLflow experiment logging.

## Model Training

Everyone's models are trained and tested on the same customer-grouped split, scored with the same metrics and logged to MLflow the same way, so all runs can be compared fairly.

### Training your model

1. Install the dependencies with `python -m pip install -r requirements.txt` and fill in `.env` (see [Configuration](#configuration)). The Learner Lab session must be running: the data comes from RDS and the runs go to MLflow.
2. Copy [Training/models/_example.py](Training/models/_example.py) to `Training/models/<github-username>.py`. The file name is your member name in MLflow.
3. Put your first model in `VERSIONS`:
   ```python
   VERSIONS = [
       Version(
           model="logistic-regression",
           classifier=LogisticRegression(max_iter=1000),
           notes="Linear model on all the shared features.",
       ),
   ]
   ```
   `model` is a short name for the run name. `classifier` is any unfitted scikit-learn classifier with `predict_proba()`. The shared code puts the team's preprocessing in front of it and logs its settings as params.
4. From the repository root, try it on 10% of the data. Nothing is logged:
   ```powershell
   python -m Training.train <github-username> --quick
   ```
5. Train it on all the data and log it to MLflow:
   ```powershell
   python -m Training.train <github-username>
   ```
   It prints the metrics, compares them with your previous version and links to the run.
6. For version 2, add a new `Version` to the end of `VERSIONS` with `problem` (which problem in version 1 it targets) and `change` (what you changed). It can't be logged without them. Then run step 5 again.
7. Open a pull request with your file. If your model needs a library that isn't in `requirements.txt`, add it, so the ETL pipeline can retrain your model.

[Training/training_template.ipynb](Training/training_template.ipynb) does steps 4 and 5 from Jupyter. Copy it to `Training/<github-username>.ipynb` first.

- Don't delete or reorder versions: the first one is v1, the second v2, and so on. `--version 1` trains an older one.
- Keep training under about 30 seconds. The ETL pipeline retrains every member's latest version and has to finish within 3 minutes, so slower models print a warning.
- `features=[...]` trains on a subset of `FEATURES` from [DataProcessing/features.py](DataProcessing/features.py).
- `--source csv` reads `cleaned/*_clean.csv` (written by notebook 1) instead of RDS.

### What each run logs

- **Name and tags:** runs are named `{batch}-{member}-{model}-v{version}`, for example `base-kylertehh-logistic-regression-v1`, and tagged with `member`, `model`, `version`, `batch`, `source` and `split_id`. Runs started by a member use the batch `base`.
- **Version 2 and later:** `problem` and `change` tags, which also make up the run's description.
- **Metrics on the test split:** the fraud-class `precision`, `recall` and `f1` at the model's default threshold, `pr_auc`, `roc_auc`, and `precision_at_5pct` and `recall_at_5pct` (within the 5% of orders the model ranks most likely to be fraud). On the training split, `train_pr_auc` and `train_roc_auc`: if they're much higher than the test ones, the model is overfitting. Also `train_time_s`.
- **Params:** the classifier's name and settings, plus `source`, `n_train`, `n_test`, `test_fraud_rate`, `n_features` and `min_category_count`.
- **Artifacts:** the model, `confusion_matrix.png` and `features.json` (the features it was trained on). The model's `predict` runs `predict_proba`, so a registered model returns fraud probabilities, not 0/1.

`split_id` is a fingerprint of the test orders. Runs with the same `split_id` were tested on the same orders. To see one member's runs in the MLflow UI, search for `tags.member = '<github-username>'` in the `spbuy-fraud-detection` experiment.

### Retraining every model

`train_all` retrains the latest version in every file in `Training/models/` (files starting with `_` are skipped) on one split of the data in RDS, and logs them. The ETL pipeline calls it after loading a batch:

```python
from Training.train import train_all
train_all(batch="<batch-name>")
```

or, from the command line, `python -m Training.train --all --batch <batch-name>`. `batch` goes into every run name, so the runs from each ETL run can be told apart. The results are printed sorted by `pr_auc`. If a model fails, the others still run; the failures are printed at the end and raised as a `RuntimeError`.