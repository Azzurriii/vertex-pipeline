from kfp.v2.dsl import component, Dataset, Input, Output, Model, Metrics
from src.config import BASE_IMAGE, TARGET_COLUMN


@component(
    base_image=BASE_IMAGE,
    output_component_file="training.yaml"
)
def training(
    preprocessed_dataset: Input[Dataset],
    model: Output[Model],
    metrics: Output[Metrics],
    hyperparameters: dict
):
    """
    Trains a RandomForest model on the preprocessed dataset.
    
    References:
    - RandomForestRegressor: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
    - train_test_split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    - MSE: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
    - R2 Score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html
    - KFP Metrics: https://www.kubeflow.org/docs/components/pipelines/v2/data-types/metrics/
    """
    import pandas as pd
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    import logging

    logging.basicConfig(level=logging.INFO)
    logging.info("Starting training...")

    # Load preprocessed dataset
    df = pd.read_csv(preprocessed_dataset.path)
    logging.info(f"Loaded dataset with shape: {df.shape}")

    # Split features and target
    from src.config import TARGET_COLUMN
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Split into train and validation sets (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=hyperparameters.get('random_state', 42)
    )
    logging.info(f"Train size: {len(X_train)}, Validation size: {len(X_val)}")

    # Initialize and train RandomForestRegressor
    rf_model = RandomForestRegressor(
        n_estimators=hyperparameters.get('n_estimators', 100),
        max_depth=hyperparameters.get('max_depth', 10),
        random_state=hyperparameters.get('random_state', 42)
    )
    rf_model.fit(X_train, y_train)
    logging.info("Model training completed!")

    # Make predictions on validation set
    y_pred = rf_model.predict(X_val)

    # Calculate metrics
    mse = mean_squared_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)

    # Log metrics to Vertex AI
    metrics.log_metric("mse", mse)
    metrics.log_metric("r2_score", r2)

    # Save the model using joblib
    # Ref: https://joblib.readthedocs.io/en/latest/persistence.html
    joblib.dump(rf_model, model.path)
    logging.info(f"Model saved to: {model.path}")
    logging.info(f"Validation MSE: {mse:.2f}")
    logging.info(f"Validation R2: {r2:.2f}")
