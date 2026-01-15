"""
House Price Prediction Pipeline

References:
- Vertex AI Pipelines: https://cloud.google.com/vertex-ai/docs/pipelines/introduction
- KFP SDK v2: https://www.kubeflow.org/docs/components/pipelines/v2/
- KFP Compiler: https://kubeflow-pipelines.readthedocs.io/en/latest/source/compiler.html
- Vertex AI PipelineJob: https://cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.PipelineJob
"""
from kfp.v2 import compiler
from kfp.v2.dsl import pipeline
from google.cloud import aiplatform

from src.config import PROJECT_ID, REGION, PIPELINE_ROOT, HYPERPARAMETERS
from src.data_ingestion import data_ingestion
from src.preprocessing import preprocessing
from src.training import training
from src.evaluation import evaluation


@pipeline(
    name="houseprice_pipeline",
    pipeline_root=PIPELINE_ROOT
)
def houseprice_pipeline():
    """
    House Price Prediction Pipeline
    
    Pipeline flow:
    1. Data Ingestion: Load data từ GCS
    2. Preprocessing: Encode categorical, scale numerical
    3. Training: Train RandomForest model
    4. Evaluation: Calculate metrics, generate report
    """
    
    # Step 1: Data Ingestion
    ingestion_task = data_ingestion()

    # Step 2: Preprocessing (depends on ingestion)
    preprocessing_task = preprocessing(
        input_dataset=ingestion_task.outputs["dataset"]
    )

    # Step 3: Training (depends on preprocessing)
    training_task = training(
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"],
        hyperparameters=HYPERPARAMETERS
    )

    # Step 4: Evaluation (depends on training and preprocessing)
    evaluation_task = evaluation(
        model=training_task.outputs["model"],
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"]
    )


if __name__ == "__main__":
    # 1. Compile the pipeline to JSON
    print("Compiling pipeline...")
    compiler.Compiler().compile(
        pipeline_func=houseprice_pipeline,
        package_path='houseprice_pipeline.json'
    )
    print("Pipeline compiled to houseprice_pipeline.json")

    # 2. Initialize Vertex AI
    print(f"Initializing Vertex AI for project: {PROJECT_ID}, region: {REGION}")
    aiplatform.init(project=PROJECT_ID, location=REGION)

    # 3. Create and run the pipeline job
    print("Submitting pipeline job...")
    SERVICE_ACCOUNT = "vertex-express@vertex-ai-484314.iam.gserviceaccount.com"
    
    pipeline_job = aiplatform.PipelineJob(
        display_name="houseprice_pipeline_job",
        template_path="houseprice_pipeline.json",
        pipeline_root=PIPELINE_ROOT
    )
    pipeline_job.run(service_account=SERVICE_ACCOUNT)
    print("Pipeline job submitted!")
