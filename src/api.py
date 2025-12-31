"""
API REST para Credit Scoring con FastAPI
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import mlflow.pyfunc
import pandas as pd
import json
from typing import List, Optional
from datetime import datetime

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

app = FastAPI(
    title="Credit Scoring API",
    description="API para predicción de riesgo crediticio",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CARGAR MODELO
# ============================================================================
# ============================================================================
# CARGAR MODELO
# ============================================================================

try:
    # Intentar cargar como sklearn (mantiene predict_proba)
    import mlflow.sklearn
    model = mlflow.sklearn.load_model("models:/credit_scoring_model/1")
    print("✅ Modelo cargado desde MLflow (sklearn)")
except Exception as e:
    print(f"⚠️ Error cargando desde MLflow: {e}")
    try:
        import os
        import glob
        # Buscar última run en mlruns
        run_paths = []
        for root, dirs, files in os.walk("mlruns"):
            if "model" in dirs:
                model_path = os.path.join(root, "model")
                if os.path.exists(os.path.join(model_path, "MLmodel")):
                    run_paths.append(model_path)
        
        if run_paths:
            # Ordenar por fecha de modificación (más reciente primero)
            latest_model = max(run_paths, key=os.path.getmtime)
            import mlflow.sklearn
            model = mlflow.sklearn.load_model(latest_model)
            print(f"✅ Modelo cargado desde: {latest_model}")
        else:
            model = None
            print("❌ No se encontró modelo entrenado")
    except Exception as e2:
        model = None
        print(f"❌ Error cargando modelo: {e2}")

try:
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
except:
    metrics = {}

# ============================================================================
# SCHEMAS
# ============================================================================

class CreditRequest(BaseModel):
    Age: int = Field(..., ge=18, le=100)
    Sex: str
    Job: int = Field(..., ge=0, le=3)
    Housing: str
    Saving_accounts: Optional[str] = None
    Checking_account: Optional[str] = None
    Credit_amount: float = Field(..., gt=0)
    Duration: int = Field(..., gt=0, le=120)
    Purpose: str
    
    class Config:
        schema_extra = {
            "example": {
                "Age": 35,
                "Sex": "male",
                "Job": 2,
                "Housing": "own",
                "Saving_accounts": "little",
                "Checking_account": "moderate",
                "Credit_amount": 5000,
                "Duration": 24,
                "Purpose": "car"
            }
        }


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    risk_score: float
    recommendation: str
    timestamp: str


class PredictionProbaResponse(BaseModel):
    prediction: str
    probability_good: float
    probability_bad: float
    risk_level: str
    timestamp: str


# ============================================================================
# FUNCIÓN HELPER: Convertir nombres de columnas
# ============================================================================

def prepare_model_input(request: CreditRequest) -> pd.DataFrame:
    """
    Convierte el request a DataFrame con nombres de columnas correctos
    (reemplaza guiones bajos por espacios)
    """
    data = request.dict()
    
    # Mapeo de nombres: API -> Modelo
    column_mapping = {
        'Age': 'Age',
        'Sex': 'Sex',
        'Job': 'Job',
        'Housing': 'Housing',
        'Saving_accounts': 'Saving accounts',
        'Checking_account': 'Checking account',
        'Credit_amount': 'Credit amount',
        'Duration': 'Duration',
        'Purpose': 'Purpose'
    }
    
    # Crear nuevo diccionario con nombres correctos
    model_data = {}
    for api_name, model_name in column_mapping.items():
        if api_name in data:
            model_data[model_name] = data[api_name]
    
    return pd.DataFrame([model_data])


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
def root():
    return {
        "message": "Credit Scoring API - MLOps Project",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict [POST]",
            "predict_proba": "/predict_proba [POST]",
            "model_info": "/model_info",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model_info")
def model_info():
    return {
        "model_name": "credit_scoring_model",
        "model_version": "1",
        "framework": "scikit-learn + imbalanced-learn",
        "algorithm": "RandomForest with SMOTE",
        "metrics": metrics,
        "features": [
            "Age", "Sex", "Job", "Housing", "Saving accounts",
            "Checking account", "Credit amount", "Duration", "Purpose"
        ]
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: CreditRequest):
    """Predicción de riesgo crediticio"""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        # Convertir request a DataFrame con nombres correctos
        input_data = prepare_model_input(request)
        
        # Predicción
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # Calcular métricas
        confidence = float(max(prediction_proba))
        risk_score = float(prediction_proba[1] * 100)
        
        # Recomendación
        if prediction == 0:  # good
            if confidence > 0.9:
                recommendation = "APROBADO - Riesgo bajo, proceder con crédito"
            elif confidence > 0.7:
                recommendation = "APROBADO CON CONDICIONES - Riesgo moderado"
            else:
                recommendation = "REVISIÓN MANUAL - Confianza baja"
        else:  # bad
            if confidence > 0.9:
                recommendation = "RECHAZADO - Riesgo alto de incumplimiento"
            elif confidence > 0.7:
                recommendation = "RECHAZADO CON APELACIÓN - Riesgo considerable"
            else:
                recommendation = "REVISIÓN MANUAL - Caso límite"
        
        return PredictionResponse(
            prediction="good" if prediction == 0 else "bad",
            confidence=confidence,
            risk_score=risk_score,
            recommendation=recommendation,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.post("/predict_proba", response_model=PredictionProbaResponse)
def predict_proba(request: CreditRequest):
    """Predicción con probabilidades"""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        input_data = prepare_model_input(request)
        
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        
        prob_bad = float(proba[1])
        if prob_bad < 0.3:
            risk_level = "BAJO"
        elif prob_bad < 0.5:
            risk_level = "MODERADO-BAJO"
        elif prob_bad < 0.7:
            risk_level = "MODERADO-ALTO"
        else:
            risk_level = "ALTO"
        
        return PredictionProbaResponse(
            prediction="good" if prediction == 0 else "bad",
            probability_good=float(proba[0]),
            probability_bad=float(proba[1]),
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.post("/batch_predict")
def batch_predict(requests: List[CreditRequest]):
    """Predicción en batch"""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        results = []
        for req in requests:
            input_data = prepare_model_input(req)
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]
            
            results.append({
                "input": req.dict(),
                "prediction": "good" if prediction == 0 else "bad",
                "confidence": float(max(proba)),
                "risk_score": float(proba[1] * 100)
            })
        
        return {
            "total_predictions": len(results),
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    print("🚀 Iniciando Credit Scoring API...")
    print("📊 Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
