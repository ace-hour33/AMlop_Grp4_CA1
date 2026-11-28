# SP-buy Fraud Detection — Pipeline Runbook

**Related work:** #14 (ETL), #15 (automated retraining), #16 (automated MLflow logging), #18 (end-to-end automation), #72 (execution and troubleshooting instructions).

## 1. What the pipeline does

Run `Pipeline.pipeline` once to:

1. Download three incoming CSV files (`customers`, `orders`, `labels`) over HTTP/HTTPS.
2. Validate input schemas and clean records using the shared data-processing functions.
3. Load the cleaned batch into AWS RDS (MySQL).
4. Retrieve joined historical **and newly loaded** training records from RDS and engineer the model features.
5. Train the latest available model version for each team member and log model runs through the shared MLflow trainer.
6. Report the total elapsed wall-clock time and whether a **successful full run** met the 180-second target.

**Important:** The RDS write happens *before* model retraining. A training or MLflow failure does **not** roll back an already committed incoming batch.

## 2. Prerequisites

- Windows PowerShell in the **repository root**, with the project's virtual environment activated.
- Python dependencies installed from `requirements.txt`.
- A correctly configured local `.env` for the team's AWS RDS connection (use the team's existing configuration; **do not commit or share credentials**).
- For **full training + logging**: accessible AWS RDS and the team's configured, running MLflow tracking server.
- Three publicly reachable HTTP/HTTPS CSV URLs whose columns match the schemas expected in `Pipeline/ingestion.py` (`EXPECTED_COLUMNS`).
- The team members' latest model definitions available under `Training/models/`.

Install dependencies if necessary:

```powershell
python -m pip install -r requirements.txt
```

Check the command-line arguments without accessing AWS:

```powershell
python -m Pipeline.pipeline --help
```

## 3. Run the pipeline

Replace each placeholder with an actual CSV URL. Use an **approved test batch** before processing any production data.

**Full automated run (writes to RDS, retrains and attempts MLflow logging):**

```powershell
python -m Pipeline.pipeline `
  --customers "https://example.com/customers.csv" `
  --orders "https://example.com/orders.csv" `
  --labels "https://example.com/labels.csv"
```

**ETL-only run (writes to RDS, prepares training data, skips training and MLflow):**

```powershell
python -m Pipeline.pipeline `
  --customers "https://example.com/customers.csv" `
  --orders "https://example.com/orders.csv" `
  --labels "https://example.com/labels.csv" `
  --skip-retrain
```

> These are syntax examples, **not** functioning test URLs. All input URLs must point to real accessible CSVs. Both modes can write to RDS, so do not use arbitrary live IDs.

## 4. Verify the results

A successful **full** run should report:

- `All tables loaded successfully.` and `RDS loading completed.`
- `Training data preparation completed.` with record count, feature count and fraud rate.
- `Starting automated model retraining...` and a result for the latest available version of each member's model.
- `ETL and automated retraining completed successfully.`
- `Total pipeline runtime: <number> seconds`
- `3-minute target: PASSED` **only if** the full run succeeded and elapsed time was under 180 seconds.

Check the team's MLflow UI for the expected run names, member/version/batch/split tags, parameters, evaluation metrics, and model artifacts. **A console success message alone is not proof that each expected team model was logged.**

A `--skip-retrain` run should print `Model retraining skipped.` and **must not** be used to claim the 3-minute full-pipeline target. A failed run similarly cannot count as a pass.

For benchmark evidence, record the date, number of incoming rows, total combined training rows, number of team models trained, runtime, MLflow run IDs, and whether the 180-second target passed. Repeat under representative conditions if the team requires a reliable performance estimate.

## 5. Local automated tests (no AWS required)

From the branch containing the relevant tests:

```powershell
python -m unittest Tests.test_full_pipeline -v
python -m unittest Tests.test_retraining_integration -v
```

These tests mock external systems to check stage ordering, failures, and reuse of prepared training data. They **do not prove** real RDS/MLflow connectivity or the 180-second target.

MLflow logging tests can be run with:

```powershell
python -m unittest Tests.test_automated_mlflow -v
```

The live ETL integration test uses actual RDS access and cleans up the temporary records it creates; it intentionally skips retraining:

```powershell
python -m Tests.test_etl_rds_live
```

Only run this when the team approves access to the live RDS database. Check that it prints `FINAL END-TO-END TEST PASSED` **and** `Test records cleaned up successfully.`

## 6. Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| CSV URL/network/schema error | Check that each URL is HTTP/HTTPS, reachable, returns a CSV, and has the required `EXPECTED_COLUMNS` in `Pipeline/ingestion.py`. |
| Cleaning fails or counts differ | Review `Cleaning summary:` for dropped/normalised records. Inspect the incoming CSV values against the shared cleaning rules. |
| RDS connection or load fails | Verify RDS availability, approved network access and local `.env` configuration. Check the `ETL loading failed` output. A failed database transaction is designed to roll back. |
| No combined training records | Verify the newly loaded orders/labels and join keys exist in RDS. Review `fetch_training_data` and the database records. |
| A particular model cannot train | Inspect its traceback, feature requirements, and model definition in `Training/models/`. The trainer can continue processing other members but reports failures. |
| MLflow unavailable/logging fails | Ask the MLflow server owner to confirm the tracking server is running and the team's tracking configuration is correct. Do not infer successful logging from mocked tests. |
| Error after `RDS loading completed.` | The incoming batch has already been committed; **do not assume it was rolled back**. Investigate before rerunning. |
| Runtime is 180 seconds or more | Record per-stage timing if needed; measure RDS retrieval, feature engineering, each model's fitting time, and MLflow uploads. Benchmark with the full roster of team models. |

## 7. Safe reruns and submission checks

- Check for duplicate or conflicting IDs before rerunning with a batch; the loader uses upserts and can update existing records.
- Never commit `.env`, exported customer/order datasets, local MLflow databases, or secrets.
- Confirm all expected members' model files are merged before the final full-pipeline demonstration.
- Retain console output and MLflow evidence for the final CA1 demo/Q&A.
- Update the GitHub task and PR status only after reviewing the test evidence and merging the appropriate dependent PRs.

**Verification status (2026-11-28):** All 15 automated tests passed. The live ETL-only test passed. Full live MLflow integration and the 180-second benchmark remain unverified.

## 8. Latest Demo Updates

**Orphan-label handling:** Labels referencing customers missing from both the incoming batch and existing RDS are skipped and counted. Their orders remain loaded. Other database errors still trigger a transaction rollback.


- The optional `--batch` argument identifies MLflow runs.
- Each execution receives a unique timestamp.
- The `--skip` abbreviation is rejected.
- Live test files are safe to import without executing.

### Automated Tests

Run all 15 tests without AWS access:

`python -m unittest discover -s Tests -p "test_*.py"`

### Full Live Benchmark

Run only with team approval and working RDS/MLflow services:

`python -m Tests.test_full_pipeline_live`

The live benchmark uses the `live-test` batch label.
Confirm successful MLflow logging and runtime below 180 seconds.
