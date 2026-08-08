# Breast Cancer MLOps Pipeline 🚀

A complete, production-ready End-to-End MLOps pipeline for predicting whether a breast tumor is **Malignant** or **Benign** using the Breast Cancer Wisconsin Diagnostic dataset.

## 🏗️ Architecture & Tools

- **Language:** Python 3.11+
- **Data Versioning:** DVC (Data Version Control)
- **Experiment Tracking:** MLflow
- **Model Registry:** MLflow SQLite Backend
- **Serving:** FastAPI & Uvicorn
- **Containerization:** Docker & Docker Compose
- **CI/CD:** GitHub Actions
- **Testing:** Pytest

## 🚀 Getting Started

### 1. Clone & Setup
```bash
git clone <your-repo-url>
cd breast-cancer-mlops
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the MLOps Pipeline
The pipeline is managed by DVC. You can run individual stages or reproduce the whole pipeline:
```bash
# Initialize and reproduce pipeline
dvc repro
```
Or manually run the stages in order:
```bash
python -m src.data_ingestion
python -m src.preprocessing
python -m src.train
```

### 3. View Experiments in MLflow
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://127.0.0.1:5000` to view runs, metrics, and registered models.

### 4. Start the Prediction API (Local)
```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://127.0.0.1:8000/docs` to test predictions in the Swagger UI.

### 5. Run with Docker Compose
To run both the FastAPI prediction service and MLflow UI in containers:
```bash
docker-compose up --build
```
- API: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5001`

## 🧪 Testing

Run the automated test suite (Testing covers preprocessing, model training, and API validation):
```bash
pytest tests/ -v
```

## 📂 Project Structure

```
breast-cancer-mlops/
├── .github/workflows/    # CI/CD pipelines
├── data/                 # Raw and processed datasets (ignored by git, tracked by DVC)
├── mlruns/               # MLflow local artifacts
├── models/               # Serialized models and scalers
├── src/                  # Application source code
│   ├── app.py            # FastAPI application
│   ├── config.py         # Centralized configuration
│   ├── data_ingestion.py # Data loading script
│   ├── evaluate.py       # Evaluation metrics and plots
│   ├── logger.py         # Custom logging setup
│   ├── predict.py        # Prediction service logic
│   ├── preprocessing.py  # Feature scaling and splitting
│   ├── schemas.py        # Pydantic data models
│   ├── train.py          # Model training and MLflow tracking
│   └── utils.py          # Helper functions
├── tests/                # Pytest unit tests
├── Dockerfile            # Production Docker image
├── docker-compose.yml    # Multi-container orchestration
├── dvc.yaml              # DVC pipeline stages
├── mlflow.db             # MLflow SQLite registry database
├── params.yaml           # Global hyperparameters
└── requirements.txt      # Python dependencies
```
