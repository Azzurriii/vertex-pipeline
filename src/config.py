# Google Cloud Project
PROJECT_ID="vertex-ai-484314"
REGION="us-central1"

# Artifact Registry (Docker image)
REPOSITORY = "vertex-ai-pipeline-example"
IMAGE_NAME = "training"
IMAGE_TAG = "latest"

# Google Cloud Storage
BUCKET_NAME = "gs://house_price_vertex"
DATA_PATH = f"{BUCKET_NAME}/data/Housing.csv"

# Pipeline
PIPELINE_ROOT_FOLDER = "pipeline_root_houseprice"
PIPELINE_ROOT = f"{BUCKET_NAME}/{PIPELINE_ROOT_FOLDER}"

# Base image cho các component
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"

# Model hyperparameters
HYPERPARAMETERS = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42
}

# Target column
TARGET_COLUMN = "price"