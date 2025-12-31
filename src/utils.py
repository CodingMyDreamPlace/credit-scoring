"""
Utilidades para el proyecto Credit Scoring MLOps
"""
import yaml
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any


def load_params(params_path: str = "params.yaml") -> Dict[str, Any]:
    """Cargar parámetros desde archivo YAML"""
    with open(params_path, 'r') as f:
        return yaml.safe_load(f)


def load_data(data_path: str) -> pd.DataFrame:
    """Cargar dataset desde CSV"""
    df = pd.read_csv(data_path)
    
    # Eliminar columna ID si existe
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    
    # Convertir strings 'NA' a NaN
    for col in ['Saving accounts', 'Checking account']:
        if col in df.columns:
            df[col] = df[col].replace('NA', pd.NA)
    
    return df


def save_metrics(metrics: Dict[str, float], output_path: str):
    """Guardar métricas en archivo JSON"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Métricas guardadas en: {output_path}")


def print_section(title: str, char: str = "=", length: int = 80):
    """Imprimir sección formateada"""
    print("\n" + char * length)
    print(f"{title.center(length)}")
    print(char * length)
