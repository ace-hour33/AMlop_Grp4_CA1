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

The limitations below and the AWS alternatives were explored in one conversation with Claude on the web: [Link](https://claude.ai/share/55f815e6-100f-4483-bba5-d187a11cb87a).

### Limitations of the original setup

**Data loss**
- The SQLite file and artifact folder live inside the container. Everything in them is wiped when a redeployment recreates the container, or when Elastic Beanstalk replaces the instance (rebuilds, platform updates, or instance failures).
- There are no backups. Registered models point to artifact files on the same disk. If that disk is lost, `models:/...@champion` points to nothing.

**Learner Lab constraints**
- Services only run while the account owner's lab session is active. Teammates can only log during that time, and only the owner can restart, redeploy or read logs.
- Resetting the lab or running out of budget deletes every resource in the account.

**Concurrency and scaling**
- SQLite allows only one writer at a time. When several team members log at once, logging can fail with `database is locked`.
- All data sits on one instance, so the environment can't scale beyond it.

**Storage and deployment**
- The nginx proxy in front of Elastic Beanstalk rejects uploads over 1 MB by default (`413 Request Entity Too Large`), so larger model files fail to log.
- The operating system, Docker images, database and model files share one disk. If it fills up, the database and the server stop working.
- The MLflow version isn't pinned, so each deployment installs the newest release and deployments aren't reproducible.

**Security**
- The server is open to the internet over plain HTTP with no login. Anyone with the URL can view or delete runs, or move the champion alias.
- Without a login, any MLflow flaw that doesn't need authentication is open to anyone on the internet. For example, CVE-2026-64849 lets an attacker with no login reach the instance's cloud credentials. It was fixed in MLflow 3.15.0, and our server runs 3.18.0, which isn't affected.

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
| `MLFLOW_TRACKING_URI` | MLflow tracking server URL |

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
python Pipeline/pipeline.py --customers "CUSTOMERS_URL" --orders "ORDERS_URL" --labels "LABELS_URL"
```

Replace the placeholders with the corresponding CSV URLs.

To view available command-line arguments:

```powershell
python Pipeline/pipeline.py --help
```

### Current Functionality

- Retrieve CSV files through HTTP/HTTPS.
- Validate the expected dataset columns.
- Preserve identifiers and country codes as strings.
- Report the number of records retrieved.

### Planned Functionality

- Shared data cleaning and transformation.
- Automated loading into AWS RDS MySQL.
- Database transaction and failure handling.
- Automated model retraining.
- Automated MLflow experiment logging.