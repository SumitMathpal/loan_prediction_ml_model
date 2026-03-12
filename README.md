# Loan Approval Prediction System

This project provides a production-ready API for predicting loan approval status based on applicant data. It uses a Random Forest model trained on historical loan data.

## Project Structure
- `main.py`: FastAPI application serving the predictions.
- `Loan_approval_prediction.pkl`: Pre-trained Random Forest model.
- `loan-approval.ipynb`: Data exploration, preprocessing, and training notebook.
- `requirements.txt`: Python dependencies.
- `test_api.py`: Script to test the API locally.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the API**:
   ```bash
   python main.py
   ```
   The API will be available at `http://127.0.0.1:8000`.

3. **API Documentation**:
   Visit `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

## API Usage

### Endpoint: `POST /predict`

**Request Body Example**:
```json
{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 5000000,
    "loan_amount": 15000000,
    "loan_term": 10,
    "cibil_score": 750,
    "residential_assets_value": 2000000,
    "commercial_assets_value": 1000000,
    "luxury_assets_value": 5000000,
    "bank_asset_value": 3000000
}
```

**Response**:
```json
{
    "prediction": "Approved",
    "status_code": 1
}
```

## Production Improvements Made
- **Lifespan Management**: Model is loaded on startup and stays in memory.
- **Robust Validation**: Input data is validated using Pydantic (CIBIL score range, categorical checks).
- **Feature Alignment**: Fixed the bug where feature columns were mismatching training data (handled dummy variables).
- **Logging**: Added structured logging for better monitoring.
- **Error Handling**: Implemented exception handling for smoother API experience.
