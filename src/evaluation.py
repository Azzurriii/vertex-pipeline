from kfp.v2.dsl import component, Dataset, Input, Output, Model, Metrics, HTML
from src.config import BASE_IMAGE, TARGET_COLUMN


@component(
    base_image=BASE_IMAGE,
    output_component_file="evaluation.yaml"
)
def evaluation(
    model: Input[Model],
    preprocessed_dataset: Input[Dataset],
    metrics: Output[Metrics],
    html: Output[HTML]
):
    """
    Evaluates the model's performance and generates visualizations.
    
    References:
    - Sklearn Metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
    - Matplotlib: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.html
    - KFP HTML Artifacts: https://www.kubeflow.org/docs/components/pipelines/v2/data-types/artifacts/
    """
    import pandas as pd
    import joblib
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import logging
    import base64
    from io import BytesIO

    logging.basicConfig(level=logging.INFO)
    logging.info("Starting evaluation...")

    # Load the model and dataset
    rf_model = joblib.load(model.path)
    df = pd.read_csv(preprocessed_dataset.path)

    # Split features and target
    from src.config import TARGET_COLUMN
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Use same split as training for consistency
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Make predictions
    y_pred = rf_model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log metrics to Vertex AI
    metrics.log_metric("mse", mse)
    metrics.log_metric("rmse", rmse)
    metrics.log_metric("mae", mae)
    metrics.log_metric("r2_score", r2)

    logging.info(f"MSE: {mse:.2f}")
    logging.info(f"RMSE: {rmse:.2f}")
    logging.info(f"MAE: {mae:.2f}")
    logging.info(f"R2 Score: {r2:.4f}")

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Actual vs Predicted scatter plot
    axes[0].scatter(y_test, y_pred, alpha=0.5)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Price')
    axes[0].set_ylabel('Predicted Price')
    axes[0].set_title('Actual vs Predicted Prices')

    # Plot 2: Feature Importance bar chart
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=True)

    axes[1].barh(feature_importance['feature'], feature_importance['importance'])
    axes[1].set_xlabel('Importance')
    axes[1].set_title('Feature Importance')

    plt.tight_layout()

    # Save plot to base64 for embedding in HTML
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close()

    # Create HTML report
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Model Evaluation Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #333; }}
            .metrics {{ background: #f5f5f5; padding: 20px; border-radius: 8px; margin: 20px 0; }}
            .metric {{ margin: 10px 0; }}
            .metric-name {{ font-weight: bold; color: #555; }}
            .metric-value {{ color: #2196F3; font-size: 1.2em; }}
            img {{ max-width: 100%; margin: 20px 0; }}
        </style>
    </head>
    <body>
        <h1>House Price Prediction - Model Evaluation Report</h1>
        
        <div class="metrics">
            <h2>Performance Metrics</h2>
            <div class="metric">
                <span class="metric-name">Mean Squared Error (MSE):</span>
                <span class="metric-value">{mse:,.2f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">Root Mean Squared Error (RMSE):</span>
                <span class="metric-value">{rmse:,.2f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">Mean Absolute Error (MAE):</span>
                <span class="metric-value">{mae:,.2f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">R² Score:</span>
                <span class="metric-value">{r2:.4f}</span>
            </div>
        </div>
        
        <h2>Visualizations</h2>
        <img src="data:image/png;base64,{img_base64}" alt="Model Evaluation Plots">
    </body>
    </html>
    """

    with open(html.path, 'w') as f:
        f.write(html_content)

    logging.info(f"Evaluation report saved to: {html.path}")
    logging.info("Evaluation completed!")
