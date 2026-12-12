from pathlib import Path
import joblib
import pandas as pd
from model.preprocess import preprocess_data

MODEL_DIR = Path(__file__).resolve().parent
processor = joblib.load(MODEL_DIR / "processor.joblib")
model = joblib.load(MODEL_DIR / "xgb_model.joblib")

def inference(data: pd.DataFrame):
    clean_df = preprocess_data(data)
    transformed = processor.transform(clean_df)
    
    pred = int(model.predict(transformed)[0])
    prob = float(model.predict_proba(transformed)[0][1])
    
    return pred, prob