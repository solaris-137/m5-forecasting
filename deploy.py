"""Cloud-first Azure ML workflow for the M5 forecasting project."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/config.yaml"
TRAINING_ENV_DESCRIPTION = "Training environment for M5 forecasting jobs"
INFERENCE_ENV_DESCRIPTION = "Inference environment for Azure online endpoint scoring"


def parse_args():
    p = argparse.ArgumentParser(description="Run cloud training and optional deployment for M5 forecasting")
    p.add_argument("--subscription_id",  required=True,  help="Azure subscription ID")
    p.add_argument("--resource_group",   required=True,  help="Azure resource group name")
    p.add_argument("--workspace",        required=True,  help="Azure ML workspace name")
    p.add_argument("--data_path",        default=None,   help="Local path to M5 CSVs (uploads to Azure if given)")
    p.add_argument("--local_model",      default="./models/lgbm_m5.pkl", help="Local model path (used only when --use_local_model is set)")
    p.add_argument("--use_local_model",   action="store_true", help="Register a local model instead of submitting the Azure training job")
    p.add_argument("--deploy_endpoint",   action="store_true", help="Create or update the online endpoint after model registration")
    p.add_argument("--endpoint_only",     action="store_true", help="Skip training and model registration; only deploy the existing registered model")
    p.add_argument("--compute_vm_size",   default=None,   help="Override Azure ML training compute VM size")
    p.add_argument("--endpoint_instance_type", default=None, help="Override managed online endpoint VM size")
    p.add_argument("--config",           default=CONFIG_PATH)
    return p.parse_args()


def _load_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.exists():
        logger.error("Config file not found: %s", path)
        sys.exit(1)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _get_latest_data_asset(ml_client, asset_name: str):
    try:
        return ml_client.data.get(asset_name, label="latest")
    except Exception:
        return None


def _require_latest_data_asset(ml_client, asset_name: str):
    asset = _get_latest_data_asset(ml_client, asset_name)
    if asset is None:
        logger.error(
            "No Azure ML data asset named '%s' exists. Provide --data_path to upload the M5 CSVs first.",
            asset_name,
        )
        sys.exit(1)
    logger.info("Using Azure ML data asset %s v%s", asset.name, asset.version)
    return asset


def _ensure_compute_cluster(ml_client, az: dict) -> None:
    from azure.core.exceptions import HttpResponseError
    from azure.ai.ml.entities import AmlCompute

    desired_name = az["compute_cluster"]
    desired_size = az["compute_vm_size"]
    desired_min = az["compute_min_nodes"]
    desired_max = az["compute_max_nodes"]

    logger.info("Ensuring compute cluster '%s' …", az["compute_cluster"])
    try:
        current = ml_client.compute.get(desired_name)
        if (
            getattr(current, "size", None) == desired_size
            and getattr(current, "min_instances", None) == desired_min
            and getattr(current, "max_instances", None) == desired_max
        ):
            logger.info("  Cluster already exists.")
            return

        logger.info(
            "  Updating cluster to size=%s min=%s max=%s …",
            desired_size,
            desired_min,
            desired_max,
        )
        cluster = AmlCompute(
            name=desired_name,
            size=desired_size,
            min_instances=desired_min,
            max_instances=desired_max,
            idle_time_before_scale_down=120,
        )
        try:
            ml_client.compute.begin_create_or_update(cluster).result()
        except HttpResponseError as exc:
            _raise_quota_guidance(exc, desired_size, is_endpoint=False)
        logger.info("  Cluster updated ✓")
    except Exception:
        cluster = AmlCompute(
            name=desired_name,
            size=desired_size,
            min_instances=desired_min,
            max_instances=desired_max,
            idle_time_before_scale_down=120,
        )
        try:
            ml_client.compute.begin_create_or_update(cluster).result()
        except HttpResponseError as exc:
            _raise_quota_guidance(exc, desired_size, is_endpoint=False)
        logger.info("  Cluster created ✓")


def _raise_quota_guidance(exc, requested_size: str, is_endpoint: bool) -> None:
    message = str(exc)
    if "ClusterMinNodesExceedCoreQuota" not in message and "quota" not in message.lower():
        raise exc

    target = "endpoint deployment" if is_endpoint else "training compute"
    hint = (
        f"{target} requested '{requested_size}', but your current Azure quota cannot fit it.\n"
        "Try a smaller DSv2 SKU such as Standard_DS3_v2 or Standard_DS2_v2, "
        "or request a family quota increase in Azure.\n"
        "You can override sizes from the CLI with "
        "`--compute_vm_size Standard_DS3_v2` and `--endpoint_instance_type Standard_DS2_v2`."
    )
    logger.error("%s", hint)
    raise SystemExit(1) from exc


def _register_training_environment(ml_client, az: dict):
    from azure.ai.ml.entities import BuildContext, Environment

    logger.info("Registering training environment '%s' …", az["training_environment_name"])
    env = Environment(
        name=az["training_environment_name"],
        description=TRAINING_ENV_DESCRIPTION,
        build=BuildContext(path="."),
    )
    ml_client.environments.create_or_update(env)
    logger.info("  Training environment registered ✓")


def _register_inference_environment(ml_client, az: dict):
    from azure.ai.ml.entities import Environment

    logger.info("Registering inference environment '%s' …", az["inference_environment_name"])
    env = Environment(
        name=az["inference_environment_name"],
        description=INFERENCE_ENV_DESCRIPTION,
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
        conda_file="azure/endpoint-conda.yml",
    )
    ml_client.environments.create_or_update(env)
    logger.info("  Inference environment registered ✓")


def _upload_data_asset(ml_client, asset_name: str, data_path: str) -> None:
    from azure.ai.ml.constants import AssetTypes
    from azure.ai.ml.entities import Data

    logger.info("Uploading data from '%s' as asset '%s' …", data_path, asset_name)
    data_asset = Data(
        path=data_path,
        type=AssetTypes.URI_FOLDER,
        name=asset_name,
        description="M5 forecasting accuracy raw CSVs",
    )
    ml_client.data.create_or_update(data_asset)
    logger.info("  Data uploaded ✓")


def main():
    args = parse_args()

    if args.use_local_model and args.endpoint_only:
        logger.error("Choose either --use_local_model or --endpoint_only, not both.")
        sys.exit(1)

    cfg = _load_config(args.config)
    config_for_job = str(Path(args.config).as_posix())

    # Patch config with CLI values
    cfg["azure"]["subscription_id"] = args.subscription_id
    cfg["azure"]["resource_group"]  = args.resource_group
    cfg["azure"]["workspace_name"]  = args.workspace
    if args.compute_vm_size:
        cfg["azure"]["compute_vm_size"] = args.compute_vm_size
    if args.endpoint_instance_type:
        cfg["azure"]["endpoint_instance_type"] = args.endpoint_instance_type

    try:
        from azure.ai.ml import MLClient, command
        from azure.ai.ml.entities import CodeConfiguration
        from azure.ai.ml.entities import (
            ManagedOnlineEndpoint,
            ManagedOnlineDeployment,
        )
        from azure.identity import DefaultAzureCredential
    except ImportError:
        logger.error("Install Azure SDK: pip install azure-ai-ml azure-identity")
        sys.exit(1)

    # ── Connect ──
    logger.info("Connecting to workspace '%s' …", args.workspace)
    credential = DefaultAzureCredential()
    ml_client  = MLClient(
        credential        = credential,
        subscription_id   = args.subscription_id,
        resource_group_name = args.resource_group,
        workspace_name    = args.workspace,
    )
    logger.info("Connected ✓")

    az = cfg["azure"]
    data_asset_name = az.get("data_asset_name", "m5-data")

    if not args.endpoint_only:
        _ensure_compute_cluster(ml_client, az)
        _register_training_environment(ml_client, az)

    # ── Upload data (optional) ──
    if args.data_path and Path(args.data_path).exists():
        _upload_data_asset(ml_client, data_asset_name, args.data_path)
    elif not args.use_local_model and not args.endpoint_only:
        _require_latest_data_asset(ml_client, data_asset_name)

    # ── Training job ──
    if not args.use_local_model and not args.endpoint_only:
        logger.info("Submitting training job …")
        data_asset = _require_latest_data_asset(ml_client, data_asset_name)
        job = command(
            display_name    = "m5-demand-forecast-training",
            experiment_name = az["experiment_name"],
            compute         = az["compute_cluster"],
            environment     = f"{az['training_environment_name']}@latest",
            code            = ".",
            command         = (
                "python src/train.py"
                " --data_path ${{inputs.data_path}}"
                " --output_model ${{outputs.model_output}}/lgbm_m5.pkl"
                f" --config {config_for_job}"
            ),
            inputs  = {"data_path": {"type": "uri_folder", "path": data_asset.id}},
            outputs = {"model_output": {"type": "uri_folder"}},
        )
        returned_job = ml_client.jobs.create_or_update(job)
        logger.info("  Job submitted: %s", returned_job.name)
        logger.info("  Waiting for job to complete …")
        ml_client.jobs.stream(returned_job.name)
        logger.info("  Training complete ✓")
        model_uri = f"azureml://jobs/{returned_job.name}/outputs/model_output"
    elif args.use_local_model:
        logger.info("Skipping training; registering local model from %s", args.local_model)
        if not Path(args.local_model).exists():
            logger.error("Local model not found: %s", args.local_model)
            sys.exit(1)
        model_uri = args.local_model
    else:
        model_uri = None

    # ── Register model ──
    registered_model = None
    if model_uri is not None:
        logger.info("Registering model '%s' …", az["model_name"])
        from azure.ai.ml.entities import Model
        from azure.ai.ml.constants import AssetTypes
        model = Model(
            path        = model_uri,
            name        = az["model_name"],
            description = "M5 LightGBM demand forecasting model",
            type        = AssetTypes.CUSTOM_MODEL,
        )
        registered_model = ml_client.models.create_or_update(model)
        logger.info("  Model registered: %s v%s ✓", registered_model.name, registered_model.version)

    # ── Deploy endpoint ──
    if not args.deploy_endpoint and not args.endpoint_only:
        logger.info("Skipping endpoint deployment. Use --deploy_endpoint to publish the service after training.")
        return

    if registered_model is None:
        try:
            registered_model = ml_client.models.get(az["model_name"], label="latest")
        except Exception as exc:
            logger.error("Could not resolve a registered model for endpoint deployment: %s", exc)
            sys.exit(1)

    _register_inference_environment(ml_client, az)

    logger.info("Creating endpoint '%s' …", az["endpoint_name"])
    endpoint = ManagedOnlineEndpoint(
        name        = az["endpoint_name"],
        description = "M5 demand forecasting managed online endpoint",
        auth_mode   = "key",
    )
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    logger.info("  Endpoint created ✓")

    logger.info("Creating deployment '%s' …", az["deployment_name"])
    deployment = ManagedOnlineDeployment(
        name            = az["deployment_name"],
        endpoint_name   = az["endpoint_name"],
        model           = registered_model.id,
        environment     = f"{az['inference_environment_name']}@latest",
        code_configuration = CodeConfiguration(code=".", scoring_script="azure/score.py"),
        instance_type   = az.get("endpoint_instance_type", az["compute_vm_size"]),
        instance_count  = az.get("endpoint_instance_count", 1),
        environment_variables = {
            "CONFIG_PATH": "configs/config.yaml",
            "MODEL_FILENAME": "lgbm_m5.pkl",
        },
    )
    ml_client.online_deployments.begin_create_or_update(deployment).result()

    # Route all traffic to this deployment
    endpoint.traffic = {az["deployment_name"]: 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    # Print scoring URI
    ep = ml_client.online_endpoints.get(az["endpoint_name"])
    logger.info("=" * 60)
    logger.info("Deployment complete ✓")
    logger.info("Scoring URI: %s", ep.scoring_uri)
    logger.info("=" * 60)
    logger.info("Test with:")
    logger.info(
        '  curl -X POST "%s" -H "Content-Type: application/json" '
        '-d \'{"item_ids":["FOODS_1_001_CA_1_evaluation"],"horizon":28}\'',
        ep.scoring_uri,
    )


if __name__ == "__main__":
    main()
