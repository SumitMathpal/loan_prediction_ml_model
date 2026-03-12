from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
import joblib
import pandas as pd
from pydantic import BaseModel

import uvicorn

app = FastAPI(title="Loan Approval Predictor")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

model = joblib.load("Loan_approval_prediction.pkl")

class LoanApplicant(BaseModel):
    no_of_dependents:int
    education:str
    self_employed:str
    income_annum:int
    loan_amount:int
    loan_term:int
    cibil_score:int
    residential_assets_value:int
    commercial_assets_value:int
    luxury_assets_value:int
    bank_asset_value:int


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(data: LoanApplicant):

    df = pd.DataFrame([data.model_dump()])

    # Encode self employed
    df["self_employed"] = df["self_employed"].map({"Yes":1,"No":0})

    # Encode education
    df["education_Graduate"] = (df["education"]=="Graduate")*1
    df["education_Not Graduate"] = (df["education"]=="Not Graduate")*1

    df.drop("education",axis=1,inplace=True)

    prediction = model.predict(df)

    result = "Approved" if prediction[0] == 1 else "Rejected"

    return {"Loan Status": result}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)