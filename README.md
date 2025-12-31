# 🏦 Credit Scoring MLOps Project

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange.svg)
![scikit-learn](https://img.shields.io/badge/sklearn-1.3+-red.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

Sistema completo de predicción de riesgo crediticio usando Machine Learning y MLOps con FastAPI, MLflow y técnicas avanzadas de balanceo de clases.

---

## 📋 Tabla de Contenidos

- [Descripción](#-descripción)
- [Demo](#-demo)
- [Características](#-características)
- [Arquitectura](#-arquitectura)
- [Métricas del Modelo](#-métricas-del-modelo)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [API Endpoints](#-api-endpoints)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Tecnologías](#-tecnologías)
- [Roadmap](#-roadmap)
- [Autor](#-autor)
- [Licencia](#-licencia)

---

## 📖 Descripción

Sistema end-to-end de evaluación de riesgo crediticio que implementa las mejores prácticas de MLOps para producción. El proyecto incluye:

- ✅ **Pipeline completo de ML** con preprocesamiento automatizado
- ✅ **API REST** para predicciones en tiempo real
- ✅ **MLflow** para tracking de experimentos y versionado de modelos
- ✅ **Feature Engineering** con transformadores personalizados
- ✅ **Balanceo de clases** usando SMOTE
- ✅ **Validación cruzada** para robustez del modelo
- ✅ **Documentación automática** con Swagger/OpenAPI

---

## 🎯 Demo

### API en Vivo

```bash
# Health check
curl http://localhost:8000/health

# Predicción de ejemplo
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "Sex": "male",
    "Job": 2,
    "Housing": "own",
    "Saving_accounts": "little",
    "Checking_account": "moderate",
    "Credit_amount": 5000,
    "Duration": 24,
    "Purpose": "car"
  }'
