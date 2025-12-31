"""
Training script con MLflow tracking
"""
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from preprocessing import create_preprocessing_pipeline
from utils import load_data, load_params, save_metrics, print_section


def prepare_data(data_path: str, params: dict):
    """
    Cargar y preparar datos
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    print_section("📊 CARGANDO Y PREPARANDO DATOS")
    
    # Cargar datos
    df = load_data(data_path)
    print(f"✓ Dataset cargado: {df.shape}")
    
    # Separar features y target
    target_col = 'Risk'
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Convertir target a binario (0/1)
    y = (y == 'bad').astype(int)
    
    print(f"✓ Features: {X.shape[1]}")
    print(f"✓ Distribución target:")
    print(f"   - Clase 0 (good): {(y==0).sum()} ({(y==0).sum()/len(y)*100:.1f}%)")
    print(f"   - Clase 1 (bad):  {(y==1).sum()} ({(y==1).sum()/len(y)*100:.1f}%)")
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=params['data']['test_size'],
        random_state=params['data']['random_state'],
        stratify=y
    )
    
    print(f"\n✓ Train set: {X_train.shape}")
    print(f"✓ Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, params: dict):
    """
    Entrenar modelo con pipeline completo
    
    Returns:
        Pipeline entrenado
    """
    print_section("🎯 ENTRENANDO MODELO")
    
    # Definir features por tipo
    numeric_features = ['Age', 'Job', 'Credit amount', 'Duration']
    categorical_features_onehot = ['Sex', 'Housing']
    categorical_features_ordinal = ['Saving accounts', 'Checking account']
    high_cardinality = ['Purpose']
    
    # Importar transformers necesarios
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from preprocessing import FeatureEngineer, CategoricalImputer
    
    # Crear ColumnTransformer (SIN envolverlo en Pipeline)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat_oh', Pipeline([
                ('imputer', CategoricalImputer(categorical_features_onehot)),
                ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
            ]), categorical_features_onehot),
            ('cat_ord', Pipeline([
                ('imputer', CategoricalImputer(categorical_features_ordinal)),
                ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
            ]), categorical_features_ordinal),
            ('high_card', Pipeline([
                ('imputer', CategoricalImputer(high_cardinality)),
                ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore', max_categories=10))
            ]), high_cardinality)
        ],
        remainder='drop'
    )
    
    # Crear pipeline completo con SMOTE + Modelo
    # Nota: ImbPipeline acepta FeatureEngineer y ColumnTransformer directamente
    model_pipeline = ImbPipeline([
        ('feature_engineer', FeatureEngineer()),
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=params['data']['random_state'])),
        ('classifier', RandomForestClassifier(**params['model']))
    ])
    
    print("✓ Pipeline creado:")
    print(f"   1. Feature Engineering")
    print(f"   2. Preprocessing (encoding + scaling)")
    print(f"   3. SMOTE (balanceo)")
    print(f"   4. RandomForest (n_estimators={params['model']['n_estimators']})")
    
    # Entrenar
    print("\n⏳ Entrenando...")
    model_pipeline.fit(X_train, y_train)
    print("✅ Modelo entrenado exitosamente")
    
    return model_pipeline



def evaluate_model(model, X_train, X_test, y_train, y_test, params: dict):
    """
    Evaluar modelo y retornar métricas
    
    Returns:
        dict con métricas
    """
    print_section("📈 EVALUANDO MODELO")
    
    # Predicciones
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Métricas
    metrics = {
        'train_accuracy': accuracy_score(y_train, y_train_pred),
        'test_accuracy': accuracy_score(y_test, y_test_pred),
        'train_precision': precision_score(y_train, y_train_pred),
        'test_precision': precision_score(y_test, y_test_pred),
        'train_recall': recall_score(y_train, y_train_pred),
        'test_recall': recall_score(y_test, y_test_pred),
        'train_f1': f1_score(y_train, y_train_pred),
        'test_f1': f1_score(y_test, y_test_pred),
        'train_auc_roc': roc_auc_score(y_train, y_train_proba),
        'test_auc_roc': roc_auc_score(y_test, y_test_proba)
    }
    
    # Imprimir métricas
    print("\n📊 MÉTRICAS:")
    print(f"\n{'Métrica':<20} {'Train':>10} {'Test':>10} {'Diff':>10}")
    print("-" * 52)
    
    for metric_name in ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']:
        train_val = metrics[f'train_{metric_name}']
        test_val = metrics[f'test_{metric_name}']
        diff = train_val - test_val
        
        print(f"{metric_name.upper():<20} {train_val:>10.4f} {test_val:>10.4f} {diff:>10.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"\n🔢 CONFUSION MATRIX (Test):")
    print(f"                Predicted")
    print(f"              0 (good)  1 (bad)")
    print(f"Actual 0    {cm[0,0]:>8}  {cm[0,1]:>8}")
    print(f"Actual 1    {cm[1,0]:>8}  {cm[1,1]:>8}")
    
    # Classification Report
    print(f"\n📋 CLASSIFICATION REPORT (Test):")
    print(classification_report(y_test, y_test_pred, target_names=['good', 'bad']))
    
    # Cross-validation
    print("\n🔄 CROSS-VALIDATION (5-fold):")
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='roc_auc',
        n_jobs=-1
    )
    print(f"   AUC-ROC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    metrics['cv_auc_mean'] = cv_scores.mean()
    metrics['cv_auc_std'] = cv_scores.std()
    
    return metrics


def main():
    """Función principal de entrenamiento"""
    
    print_section("🚀 CREDIT SCORING - TRAINING PIPELINE", char="=", length=80)
    
    # Cargar parámetros
    params = load_params('params.yaml')
    print("✓ Parámetros cargados")
    
    # Configurar MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("credit-scoring")
    
    # Iniciar run de MLflow
    with mlflow.start_run(run_name="RandomForest_v1"):
        
        # Log de parámetros
        mlflow.log_params(params['model'])
        mlflow.log_params(params['data'])
        
        # 1. Preparar datos
        X_train, X_test, y_train, y_test = prepare_data('data/credit_data.csv', params)
        
        # 2. Entrenar modelo
        model = train_model(X_train, y_train, params)
        
        # 3. Evaluar modelo
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, params)
        
        # Log de métricas
        mlflow.log_metrics(metrics)
        
        # Guardar modelo
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name="credit_scoring_model"
        )
        
        # Guardar métricas localmente
        save_metrics(metrics, 'metrics.json')
        
        print_section("✅ ENTRENAMIENTO COMPLETADO", char="=", length=80)
        print(f"\n🎯 Métricas clave:")
        print(f"   • Test Accuracy: {metrics['test_accuracy']:.4f}")
        print(f"   • Test AUC-ROC:  {metrics['test_auc_roc']:.4f}")
        print(f"   • Test F1-Score: {metrics['test_f1']:.4f}")
        
        print(f"\n📊 MLflow UI:")
        print(f"   Ejecuta: mlflow ui")
        print(f"   Abre: http://localhost:5000")
        
        return model, metrics


if __name__ == "__main__":
    model, metrics = main()
