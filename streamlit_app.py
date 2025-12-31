"""
Streamlit App para Credit Scoring
Dashboard interactivo para predicción de riesgo crediticio
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import mlflow.sklearn
import os
import glob
from datetime import datetime

# ============================================================================
# CONFIGURACIÓN DE PÁGINA
# ============================================================================

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CARGAR MODELO
# ============================================================================

@st.cache_resource
def load_model():
    """Cargar modelo desde MLflow"""
    try:
        # Buscar última run
        run_paths = []
        for root, dirs, files in os.walk("mlruns"):
            if "model" in dirs:
                model_path = os.path.join(root, "model")
                if os.path.exists(os.path.join(model_path, "MLmodel")):
                    run_paths.append(model_path)
        
        if run_paths:
            latest_model = max(run_paths, key=os.path.getmtime)
            model = mlflow.sklearn.load_model(latest_model)
            return model, None
        else:
            return None, "No se encontró modelo entrenado"
    except Exception as e:
        return None, f"Error cargando modelo: {str(e)}"

model, error = load_model()

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bank-building.png", width=80)
    st.title("🏦 Credit Scoring")
    st.markdown("---")
    
    st.markdown("### 📊 Información del Sistema")
    st.info("""
    **Modelo:** RandomForest con SMOTE  
    **Accuracy:** 91.5%  
    **AUC-ROC:** 96.37%  
    **Features:** 9 variables
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Interpretación")
    st.success("**BAJO (0-30%):** Aprobación recomendada")
    st.warning("**MODERADO (30-70%):** Revisión manual")
    st.error("**ALTO (70-100%):** Rechazo recomendado")
    
    st.markdown("---")
    st.markdown("#### 👨‍💻 Desarrollado por")
    st.markdown("**[Tu Nombre]**")
    st.markdown("[GitHub](https://github.com/tu-usuario) | [LinkedIn](https://linkedin.com/in/tu-perfil)")

# ============================================================================
# MAIN APP
# ============================================================================

st.title("🏦 Sistema de Evaluación de Riesgo Crediticio")
st.markdown("### Predicción basada en Machine Learning con MLOps")

# Verificar si el modelo está cargado
if model is None:
    st.error(f"⚠️ {error}")
    st.info("💡 Ejecuta `python src/train.py` primero para entrenar el modelo")
    st.stop()

st.success("✅ Modelo cargado correctamente")
st.markdown("---")

# ============================================================================
# FORMULARIO DE ENTRADA
# ============================================================================

st.markdown("## 📝 Datos del Solicitante")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 👤 Información Personal")
    age = st.slider("Edad", 18, 80, 35)
    sex = st.selectbox("Género", ["male", "female"])
    job = st.selectbox("Nivel de Empleo", 
                       [0, 1, 2, 3], 
                       format_func=lambda x: ["Sin calificar", "Calificado", "Altamente calificado", "Gerencial"][x],
                       index=2)

with col2:
    st.markdown("#### 🏠 Situación Financiera")
    housing = st.selectbox("Vivienda", ["own", "rent", "free"])
    saving_accounts = st.selectbox("Cuenta de Ahorros", 
                                   ["N/A", "little", "moderate", "quite rich", "rich"],
                                   index=1)
    checking_account = st.selectbox("Cuenta Corriente",
                                    ["N/A", "little", "moderate", "rich"],
                                    index=2)

with col3:
    st.markdown("#### 💰 Detalles del Crédito")
    credit_amount = st.number_input("Monto del Crédito ($)", 250, 20000, 5000, 100)
    duration = st.slider("Duración (meses)", 6, 72, 24)
    purpose = st.selectbox("Propósito", [
        "car", "radio/TV", "furniture/equipment", "business", 
        "education", "repairs", "domestic appliances", "vacation/others"
    ])

st.markdown("---")

# ============================================================================
# BOTÓN DE PREDICCIÓN
# ============================================================================

if st.button("🔍 Evaluar Solicitud de Crédito", type="primary", use_container_width=True):
    
    # Preparar datos
    input_data = pd.DataFrame([{
        'Age': age,
        'Sex': sex,
        'Job': job,
        'Housing': housing,
        'Saving accounts': None if saving_accounts == "N/A" else saving_accounts,
        'Checking account': None if checking_account == "N/A" else checking_account,
        'Credit amount': credit_amount,
        'Duration': duration,
        'Purpose': purpose
    }])
    
    # Predicción
    try:
        with st.spinner("Analizando solicitud..."):
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]
            
            confidence = float(max(proba))
            risk_score = float(proba[1] * 100)
            
            # Determinar resultado
            prediction_label = "APROBADO ✅" if prediction == 0 else "RECHAZADO ❌"
            
            # Determinar recomendación
            if risk_score < 30:
                risk_level = "BAJO"
                risk_color = "green"
                recommendation = "✅ APROBAR - Riesgo bajo de incumplimiento"
            elif risk_score < 70:
                risk_level = "MODERADO"
                risk_color = "orange"
                recommendation = "⚠️ REVISIÓN MANUAL - Requiere evaluación adicional"
            else:
                risk_level = "ALTO"
                risk_color = "red"
                recommendation = "❌ RECHAZAR - Alto riesgo de incumplimiento"
        
        st.markdown("---")
        st.markdown("## 📊 Resultados del Análisis")
        
        # ============================================================================
        # RESULTADOS
        # ============================================================================
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Decisión",
                value=prediction_label,
                delta="Bueno" if prediction == 0 else "Malo"
            )
        
        with col2:
            st.metric(
                label="Confianza del Modelo",
                value=f"{confidence*100:.1f}%"
            )
        
        with col3:
            st.metric(
                label=f"Nivel de Riesgo: {risk_level}",
                value=f"{risk_score:.1f}%"
            )
        
        # Recomendación
        if risk_score < 30:
            st.success(f"**{recommendation}**")
        elif risk_score < 70:
            st.warning(f"**{recommendation}**")
        else:
            st.error(f"**{recommendation}**")
        
        # ============================================================================
        # GRÁFICOS
        # ============================================================================
        
        st.markdown("---")
        st.markdown("### 📈 Análisis de Probabilidades")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=risk_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Score", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "red"}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': risk_color},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#90EE90'},
                        {'range': [30, 70], 'color': '#FFD700'},
                        {'range': [70, 100], 'color': '#FF6B6B'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Bar Chart
            fig = go.Figure(data=[
                go.Bar(
                    x=['Buen Crédito', 'Mal Crédito'],
                    y=[proba[0]*100, proba[1]*100],
                    marker_color=['green', 'red'],
                    text=[f"{proba[0]*100:.1f}%", f"{proba[1]*100:.1f}%"],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="Distribución de Probabilidades",
                yaxis_title="Probabilidad (%)",
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # ============================================================================
        # DETALLES ADICIONALES
        # ============================================================================
        
        with st.expander("📋 Ver Detalles de la Solicitud"):
            details_df = pd.DataFrame({
                'Campo': ['Edad', 'Género', 'Empleo', 'Vivienda', 'Ahorros', 'Cuenta Corriente', 
                         'Monto', 'Duración', 'Propósito'],
                'Valor': [age, sex, job, housing, saving_accounts, checking_account,
                         f"${credit_amount:,}", f"{duration} meses", purpose]
            })
            st.dataframe(details_df, use_container_width=True, hide_index=True)
        
        with st.expander("🔬 Interpretación del Modelo"):
            st.markdown(f"""
            **Cómo interpretar estos resultados:**
            
            - **Predicción:** {prediction_label}
            - **Confianza:** {confidence*100:.1f}% - El modelo está {"muy" if confidence > 0.9 else "moderadamente" if confidence > 0.7 else "poco"} seguro
            - **Risk Score:** {risk_score:.1f}% - Probabilidad de que el crédito sea malo
            - **Nivel de Riesgo:** {risk_level}
            
            **Factores que influyen en la decisión:**
            - Duración del crédito: {"Alta" if duration > 36 else "Moderada" if duration > 24 else "Baja"}
            - Monto solicitado: {"Alto" if credit_amount > 10000 else "Moderado" if credit_amount > 5000 else "Bajo"}
            - Situación financiera: {"Estable" if saving_accounts not in ["N/A", "little"] else "A mejorar"}
            """)
        
        # Timestamp
        st.caption(f"Análisis realizado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        st.error(f"❌ Error en la predicción: {str(e)}")
        st.exception(e)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p style='color: gray'>
        🏦 Credit Scoring System v1.0 | Powered by MLflow + Streamlit<br>
        📊 Modelo: RandomForest | Accuracy: 91.5% | AUC-ROC: 96.37%
    </p>
</div>
""", unsafe_allow_html=True)
