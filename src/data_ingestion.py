from kfp.v2.dsl import component, Dataset, Output
from src.config import BASE_IMAGE, DATA_PATH


@component(
    base_image=BASE_IMAGE,
    output_component_file="data_ingestion.yaml"
)
def data_ingestion(
    dataset: Output[Dataset]
):
    """
    Loads and prepares the house price dataset.
    
    References:
    - KFP Components: https://www.kubeflow.org/docs/components/pipelines/v2/components/
    - Output Artifacts: https://www.kubeflow.org/docs/components/pipelines/v2/data-types/artifacts/
    """
    import pandas as pd
    import logging

    logging.basicConfig(level=logging.INFO)
    logging.info("Starting data ingestion...")

    # Load dataset from GCS bucket
    # Ref: https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
    # pandas hỗ trợ đọc trực tiếp từ GCS với gcsfs
    from src.config import DATA_PATH
    df = pd.read_csv(DATA_PATH)

    logging.info(f"Dataset shape: {df.shape}")
    logging.info(f"Columns: {df.columns.tolist()}")

    # Save the dataset to output artifact
    logging.info(f"Saving dataset to {dataset.path}...")
    df.to_csv(dataset.path, index=False)
    logging.info("Data ingestion completed!")
