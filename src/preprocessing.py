from kfp.v2.dsl import component, Dataset, Input, Output
from src.config import BASE_IMAGE, TARGET_COLUMN


@component(
    base_image=BASE_IMAGE,
    output_component_file="preprocessing.yaml"
)
def preprocessing(
    input_dataset: Input[Dataset],
    preprocessed_dataset: Output[Dataset],
):
    """
    Preprocesses the dataset for training.
    
    References:
    - StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    - LabelEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelEncoder.html
    - KFP Input/Output: https://www.kubeflow.org/docs/components/pipelines/v2/data-types/artifacts/
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    import logging

    logging.basicConfig(level=logging.INFO)
    logging.info("Starting preprocessing...")

    # Load the dataset
    df = pd.read_csv(input_dataset.path)
    logging.info(f"Loaded dataset with shape: {df.shape}")

    # Identify categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Remove target column from numerical cols for scaling
    from src.config import TARGET_COLUMN
    if TARGET_COLUMN in numerical_cols:
        numerical_cols.remove(TARGET_COLUMN)

    logging.info(f"Categorical columns: {categorical_cols}")
    logging.info(f"Numerical columns: {numerical_cols}")

    # Encode categorical features using LabelEncoder
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])

    # Scale numerical features using StandardScaler (z-score normalization)
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

    # Save preprocessed dataset
    df.to_csv(preprocessed_dataset.path, index=False)
    logging.info(f"Preprocessed dataset saved to: {preprocessed_dataset.path}")
    logging.info("Preprocessing completed!")
