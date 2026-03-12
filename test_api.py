import requests
import json

url = "http://127.0.0.1:8000/predict"

payload = {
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

try:
    response = requests.post(url, json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except requests.exceptions.ConnectionError:
    print("Error: Could not connect to the server. Make sure main.py is running.")
except Exception as e:
    print(f"An error occurred: {e}")
