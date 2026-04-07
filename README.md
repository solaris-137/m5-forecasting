# M5 Demand Forecasting

Production-oriented demand forecasting for the [M5 Walmart dataset](https://www.kaggle.com/c/m5-forecasting-accuracy), with a packaged training pipeline, artifact-backed FastAPI service, monitoring dashboard, Docker runtime, and a cloud-first Azure ML workflow.

## What Changed

This project now behaves like a deployable service instead of a loose collection of scripts:

- Real Python package under `m5_forecasting/`
- Validated YAML config in `configs/config.yaml`
- Artifact-backed inference instead of placeholder predictions
- Service layer shared by CLI and API
- Azure online endpoint scoring script that loads the registered model from `AZUREML_MODEL_DIR`
- Health, items, metrics, and predict endpoints
- Test suite covering metrics, inference ordering, and API behavior
- Hardened Docker image with health checks and non-root runtime

## Project Layout

```text
m5-forecasting/
├── m5_forecasting/
│   ├── api.py
│   ├── artifact.py
│   ├── baseline.py
│   ├── config.py
│   ├── dashboard.py
│   ├── features.py
│   ├── inference.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── service.py
│   └── training.py
├── src/
│   ├── train.py
│   └── predict.py
├── api/
│   └── app.py
├── monitoring/
│   └── dashboard.py
├── configs/
│   └── config.yaml
├── azure/
│   ├── environment.yml
│   └── job.yml
├── tests/
├── Dockerfile
├── deploy.py
├── pyproject.toml
└── requirements.txt
```

## Forecasting Approach

- Item-level LightGBM ensemble with recursive multi-step forecasting
- Stronger calendar, lag, rolling, price, and SNAP features
- Baseline benchmarking with `NaiveLast7`, `SeasonalNaive`, and `MovingAverage`
- Backtest metrics logged to `logs/metrics.jsonl`
- Production artifact includes:
  - forecast table
  - backtest results
  - item catalog
  - feature list
  - trained model ensemble when future forecasting is available

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add the M5 CSVs

Place the Kaggle files in `./data/`:

```text
data/
├── sales_train_evaluation.csv
├── calendar.csv
├── sell_prices.csv
└── sample_submission.csv
```

## Workflow 1: Train Locally, Then Move to Cloud

Use this when you want to debug or validate locally first, then register or deploy that finished artifact in Azure ML.

### 3. Train locally

```bash
python src/train.py --data_path ./data --output_model ./models/lgbm_m5.pkl
```

This creates:

- `models/lgbm_m5.pkl`
- `logs/metrics.jsonl`

If you want a quick real-data sanity check before a full run, use the smoke config:

```bash
python src/train.py \
  --config configs/smoke_test.yaml \
  --data_path ./data \
  --output_model ./models/lgbm_m5_smoke.pkl
```

### 4. Export forecasts locally

```bash
python src/predict.py --model ./models/lgbm_m5.pkl --output ./predictions.csv
```

Optional filters:

```bash
python src/predict.py \
  --model ./models/lgbm_m5.pkl \
  --item_ids FOODS_1_001_CA_1_evaluation,FOODS_1_002_CA_1_evaluation \
  --horizon 14 \
  --output ./predictions.csv
```

### 5. Run the API locally

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Available endpoints:

- `GET /health`
- `GET /items`
- `GET /metrics`
- `POST /predict`

Example request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"item_ids":["FOODS_1_001_CA_1_evaluation"],"horizon":28}'
```

Example response:

```json
{
  "forecasts": {
    "FOODS_1_001_CA_1_evaluation": [1.2, 1.1, 1.4]
  },
  "horizon": 28,
  "forecast_days": ["d_1942", "d_1943", "d_1944"],
  "unknown_item_ids": []
}
```

### 6. Register that local artifact in Azure ML and deploy it

```bash
python deploy.py \
  --subscription_id <SUBSCRIPTION_ID> \
  --resource_group <RESOURCE_GROUP> \
  --workspace <WORKSPACE_NAME> \
  --use_local_model \
  --local_model ./models/lgbm_m5.pkl \
  --deploy_endpoint
```

If your Azure subscription has a small DSv2 quota, you can override the defaults without editing the config:

```bash
python deploy.py \
  --subscription_id <SUBSCRIPTION_ID> \
  --resource_group <RESOURCE_GROUP> \
  --workspace <WORKSPACE_NAME> \
  --use_local_model \
  --local_model ./models/lgbm_m5.pkl \
  --deploy_endpoint \
  --compute_vm_size Standard_DS3_v2 \
  --endpoint_instance_type Standard_DS2_v2
```

That flow:

- trains entirely on your machine
- stores the artifact under `./models/`
- uploads that finished artifact to Azure ML
- registers it as the latest model
- deploys the Azure online endpoint

## Workflow 2: Train Directly on Cloud

Use this when you want Azure ML to do the full training run and artifact creation on cloud compute.

### 3. Submit training to Azure ML

```bash
python deploy.py \
  --subscription_id <SUBSCRIPTION_ID> \
  --resource_group <RESOURCE_GROUP> \
  --workspace <WORKSPACE_NAME> \
  --data_path ./data
```

That command:

- uploads the dataset to Azure ML if `--data_path` is provided
- submits the training job on Azure compute
- registers the resulting model
- stops there unless you also add `--deploy_endpoint`

### 4. Deploy the endpoint after cloud training

```bash
python deploy.py \
  --subscription_id <SUBSCRIPTION_ID> \
  --resource_group <RESOURCE_GROUP> \
  --workspace <WORKSPACE_NAME> \
  --deploy_endpoint
```

The endpoint deployment now uses Azure ML's scoring-script pattern with [azure/score.py](/Users/mrarchfiend/m5-forecasting/azure/score.py), so the registered artifact is loaded from Azure's mounted model directory rather than relying on the local FastAPI container layout.

### 5. Invoke the deployed cloud endpoint

```bash
az ml online-endpoint invoke \
  --name <ENDPOINT_NAME> \
  --resource-group <RESOURCE_GROUP> \
  --workspace-name <WORKSPACE_NAME> \
  --request-file azure/sample-request.json
```

## Dashboard, Verification, and Docker

### Run the dashboard locally

```bash
python monitoring/dashboard.py
```

### Run the automated checks

```bash
python -m unittest discover -s tests -v
```

### Build Docker locally

```bash
docker build -t m5-forecasting .
```

```bash
docker run \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/configs:/app/configs \
  m5-forecasting
```

## Notes

- Workflow 1 and Workflow 2 are both supported. You do not need to train locally before using Azure ML.
- The API serves forecasts from the trained artifact. Retrain when you refresh source data.
- If `calendar.csv` does not include days beyond the observed sales horizon, the service falls back to serving the latest backtest horizon and marks the artifact as `holdout`.
- GitHub Actions CI in [.github/workflows/ci.yml](/Users/mrarchfiend/m5-forecasting/.github/workflows/ci.yml) runs compile checks and the unit suite on every push and pull request.
- Relative paths in the config resolve from the repository root.
