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