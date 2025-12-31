import pandas as pd
import numpy as np

# Cargar datos
df = pd.read_csv('data/credit_data.csv')

# Eliminar columna ID
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

print(f"Dataset original: {df.shape}")
print(f"Columnas: {df.columns.tolist()}")

# =========================================================================
# CREAR TARGET "Risk" CON REGLAS DE NEGOCIO REALISTAS
# =========================================================================

# Inicializar score de riesgo (0-100, menor = mejor)
df['risk_score'] = 50  # Neutral

# Regla 1: Alto monto de crédito = más riesgo
df.loc[df['Credit amount'] > df['Credit amount'].quantile(0.75), 'risk_score'] += 15
df.loc[df['Credit amount'] < df['Credit amount'].quantile(0.25), 'risk_score'] -= 10

# Regla 2: Duración larga = más riesgo
df.loc[df['Duration'] > 36, 'risk_score'] += 20
df.loc[df['Duration'] <= 12, 'risk_score'] -= 10

# Regla 3: Edad joven = más riesgo
df.loc[df['Age'] < 25, 'risk_score'] += 10
df.loc[df['Age'] > 50, 'risk_score'] -= 10

# Regla 4: Job skill level (0=sin calificación, 3=alta calificación)
df.loc[df['Job'] == 0, 'risk_score'] += 15
df.loc[df['Job'] == 3, 'risk_score'] -= 10

# Regla 5: No tener savings accounts = más riesgo
df.loc[df['Saving accounts'].isna(), 'risk_score'] += 10
df.loc[df['Saving accounts'] == 'rich', 'risk_score'] -= 15
df.loc[df['Saving accounts'] == 'quite rich', 'risk_score'] -= 10

# Regla 6: No tener checking account = más riesgo
df.loc[df['Checking account'].isna(), 'risk_score'] += 10
df.loc[df['Checking account'] == 'rich', 'risk_score'] -= 15
df.loc[df['Checking account'] == 'moderate', 'risk_score'] -= 5

# Regla 7: Housing rent = más riesgo que own
df.loc[df['Housing'] == 'rent', 'risk_score'] += 8
df.loc[df['Housing'] == 'own', 'risk_score'] -= 5

# Regla 8: Purpose arriesgados
high_risk_purposes = ['business', 'vacation/others']
df.loc[df['Purpose'].isin(high_risk_purposes), 'risk_score'] += 12

# Regla 9: Ratio credit/duration alto = más riesgo
df['credit_per_month'] = df['Credit amount'] / df['Duration']
df.loc[df['credit_per_month'] > df['credit_per_month'].quantile(0.75), 'risk_score'] += 10

# Añadir algo de aleatoriedad (±5 puntos)
np.random.seed(42)
df['risk_score'] += np.random.randint(-5, 6, size=len(df))

# Normalizar score entre 0-100
df['risk_score'] = df['risk_score'].clip(0, 100)

# Convertir score a clasificación binaria
# Threshold: 60 = bad, <60 = good (aproximadamente 70/30 split)
df['Risk'] = 'good'
df.loc[df['risk_score'] >= 60, 'Risk'] = 'bad'

# Eliminar columnas auxiliares
df = df.drop(['risk_score', 'credit_per_month'], axis=1)

# Mostrar distribución
print("\n" + "="*60)
print("✅ COLUMNA 'Risk' CREADA EXITOSAMENTE")
print("="*60)
print(f"\nDistribución del target:")
print(df['Risk'].value_counts())
print(f"\nProporción:")
print(df['Risk'].value_counts(normalize=True) * 100)

# Guardar dataset con Risk
df.to_csv('data/credit_data.csv', index=False)
print(f"\n✅ Dataset guardado en: data/credit_data.csv")
print(f"📊 Shape final: {df.shape}")
print(f"📋 Columnas: {df.columns.tolist()}")
