"""
Pipeline de preprocessing para Credit Scoring
- Manejo de valores nulos
- Feature engineering
- Encoding de categóricas
- Escalado
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
  

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Crear features adicionales"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # Feature 1: Credit per month
        X['Credit_per_month'] = X['Credit amount'] / X['Duration']
        
        # Feature 2: Has savings (binarizar)
        X['Has_savings'] = (~X['Saving accounts'].isna()).astype(int)
        
        # Feature 3: Has checking (binarizar)
        X['Has_checking'] = (~X['Checking account'].isna()).astype(int)
        
        # Feature 4: Age groups
        X['Age_group'] = pd.cut(X['Age'], bins=[0, 25, 35, 50, 100], 
                                labels=['young', 'adult', 'middle', 'senior'])
        
        return X


class CategoricalImputer(BaseEstimator, TransformerMixin):
    """Imputar categóricas con 'Unknown'"""
    
    def __init__(self, columns):
        self.columns = columns
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                X[col] = X[col].fillna('Unknown')
        return X


def create_preprocessing_pipeline():
    """
    Crear pipeline completo de preprocessing
    
    Returns:
        Pipeline de scikit-learn
    """
    
    # Definir features por tipo
    numeric_features = ['Age', 'Job', 'Credit amount', 'Duration']
    
    categorical_features_onehot = ['Sex', 'Housing']
    
    categorical_features_ordinal = ['Saving accounts', 'Checking account']
    
    high_cardinality = ['Purpose']
    
    # Pipeline para numéricas
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    # Pipeline para categóricas one-hot (baja cardinalidad)
    categorical_transformer_onehot = Pipeline(steps=[
        ('imputer', CategoricalImputer(categorical_features_onehot)),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Pipeline para categóricas ordinales
    categorical_transformer_ordinal = Pipeline(steps=[
        ('imputer', CategoricalImputer(categorical_features_ordinal)),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Pipeline para alta cardinalidad
    high_card_transformer = Pipeline(steps=[
        ('imputer', CategoricalImputer(high_cardinality)),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore', max_categories=10))
    ])
    
    # Combinar todos los transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat_oh', categorical_transformer_onehot, categorical_features_onehot),
            ('cat_ord', categorical_transformer_ordinal, categorical_features_ordinal),
            ('high_card', high_card_transformer, high_cardinality)
        ],
        remainder='drop'  # Eliminar features no especificadas
    )
    
    # Pipeline completo con feature engineering
    full_pipeline = Pipeline(steps=[
        ('feature_engineer', FeatureEngineer()),
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline


def get_feature_names(pipeline, X):
    """
    Obtener nombres de features después del preprocessing
    
    Args:
        pipeline: Pipeline de scikit-learn fitted
        X: DataFrame original
        
    Returns:
        Lista de nombres de features
    """
    try:
        # Después de fit, obtener nombres de ColumnTransformer
        ct = pipeline.named_steps['preprocessor']
        
        feature_names = []
        
        for name, trans, cols in ct.transformers_:
            if name == 'remainder':
                continue
            
            if hasattr(trans, 'get_feature_names_out'):
                feature_names.extend(trans.get_feature_names_out(cols))
            else:
                feature_names.extend(cols)
        
        return feature_names
    
    except Exception as e:
        print(f"⚠️ No se pudieron extraer nombres de features: {e}")
        return None


if __name__ == "__main__":
    """Test del pipeline"""
    from utils import load_data
    
    print("🧪 Testeando pipeline de preprocessing...")
    
    # Cargar datos
    df = load_data('../data/credit_data.csv')
    print(f"✓ Datos cargados: {df.shape}")
    
    # Separar X y y
    X = df.drop('Risk', axis=1)
    y = df['Risk']
    
    # Crear y aplicar pipeline
    pipeline = create_preprocessing_pipeline()
    X_transformed = pipeline.fit_transform(X)
    
    print(f"✓ Shape original: {X.shape}")
    print(f"✓ Shape transformado: {X_transformed.shape}")
    print(f"✓ Tipo: {type(X_transformed)}")
    
    # Obtener nombres de features
    feature_names = get_feature_names(pipeline, X)
    if feature_names:
        print(f"✓ Features generadas: {len(feature_names)}")
    
    print("\n✅ Pipeline de preprocessing funcionando correctamente!")
