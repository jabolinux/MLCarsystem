# Detección de Anomalías Vehiculares - Isolation Forest

**Elaborado por:** Jaime Alfredo Bonilla Pérez  TEKIRYOS SAS
**Fecha:** 1 de abril de 2026  
**Dataset:** https://www.kaggle.com/datasets/yashdev01/vehicle-energy-and-telemetry-dataset

---

## Tabla de Contenidos

1. [Descripción del Proyecto](#descripción-del-proyecto)
2. [Estructura de Carpetas](#estructura-de-carpetas)
3. [Scripts](#scripts)
4. [Modelo](#modelo)
5. [Resultados](#resultados)
6. [Documentación](#documentación)
7. [Cómo Usar](#cómo-usar)
8. [Hallazgos Principales](#hallazgos-principales)
9. [Requisitos](#requisitos)

---

## Descripción del Proyecto

Proyecto de machine learning para detectar anomalías en el funcionamiento de vehículos usando datos de telemetría. Se utilizó **Isolation Forest** para detección no supervisada de anomalías en un dataset de 5M+ registros.

**Resultados principales:**
- 5,000,000 registros procesados
- 250,000 anomalías detectadas (5%)
- 7 features críticas identificadas
- Modelo entrenado y listo para producción

---

## Estructura de Carpetas

```
carsystem/
├── vehicle_data.csv              # Dataset original (910 MB, 5M+ filas)
├── Scripts/
│   ├── anomaly_detection.py
│   ├── anomaly_detection_critical.py
│   ├── train_full_dataset.py
│   ├── feature_importance.py
│   └── feature_importance_all.py
├── modelo/
│   ├── isolation_forest_model.pkl
│   └── scaler.pkl
├── Resultados/
│   ├── anomaly_results.csv
│   ├── anomaly_results_critical.csv
│   ├── anomaly_results_full.csv
│   ├── vehicle_anomaly_summary_full.csv
│   └── feature_importance_all.csv
├── Documentación/
│   ├── analisis.pdf
│   └── plan_mlops.pdf
├── Entrega/                      # Carpeta completa para entrega
│   ├── README.pdf
│   ├── scripts/
│   ├── modelo/
│   ├── resultados/
│   └── documentacion/
└── README.md                     # Este archivo
```

---

## Scripts

### 1. anomaly_detection.py
- **Descripción:** Detección de anomalías con 14 features originales
- **Uso:** `python Scripts/anomaly_detection.py`
- **Datos procesados:** 100,000 registros
- **Anomalías detectadas:** 5,000 (5%)

### 2. anomaly_detection_critical.py ⭐ RECOMENDADO
- **Descripción:** Detección con 7 features críticas
- **Uso:** `python Scripts/anomaly_detection_critical.py`
- **Features:** MAF, RPM, Load, Fuel Trim, SOC, Voltage, Speed

### 3. train_full_dataset.py ⭐ RECOMENDADO
- **Descripción:** Entrenamiento con dataset completo (5M registros)
- **Uso:** `python Scripts/train_full_dataset.py`
- **Tiempo de ejecución:** ~2.6 minutos
- **Genera:** Modelo entrenado + resultados completos

### 4. feature_importance.py
- **Descripción:** Análisis de importancia de features (14 features)
- **Uso:** `python Scripts/feature_importance.py`

### 5. feature_importance_all.py
- **Descripción:** Análisis de importancia de features (29 features numéricas)
- **Uso:** `python Scripts/feature_importance_all.py`

---

## Modelo

Archivos del modelo entrenado en carpeta `modelo/`:

### isolation_forest_model.pkl (146 MB)
- Modelo Isolation Forest entrenado con 5M registros
- 200 estimadores, contamination=5%
- Listo para predicción en tiempo real

### scaler.pkl (1 KB)
- StandardScaler para preprocesamiento
- Mismo scaler usado en entrenamiento

---

## Resultados

### CSV Files en carpeta `Resultados/`:

| Archivo | Tamaño | Descripción |
|---------|--------|-------------|
| anomaly_results.csv | 20 MB | 100K registros, 14 features |
| anomaly_results_critical.csv | 20 MB | 100K registros, 7 features |
| anomaly_results_full.csv | 388 MB | **5M registros, 7 features** |
| vehicle_anomaly_summary_full.csv | 11 KB | Resumen por vehículo |
| feature_importance_all.csv | 3 KB | Ranking de 29 features |

---

## Documentación

### 1. analisis.pdf (181 KB)
**Contenido:**
- Justificación de Isolation Forest
- Features críticas por categoría
- Resultados con 100K y 5M registros
- Comparación entre muestras
- Vehículos críticos identificados
- Conclusiones y recomendaciones

### 2. plan_mlops.pdf (224 KB)
**Contenido:**
- Arquitectura MLOps (5 capas)
- Herramientas seleccionadas (9 categorías)
- Plan de implementación (6 fases, 12 semanas)
- Pipeline de producción
- Métricas de éxito
- Roadmap Q2-Q4 2026

---

## Cómo Usar el Modelo

### Predicción con Modelo Entrenado

```python
import pandas as pd
import joblib

# Cargar modelo
model = joblib.load('modelo/isolation_forest_model.pkl')
scaler = joblib.load('modelo/scaler.pkl')

# Cargar datos
df = pd.read_csv('nuevos_datos.csv')

# Features críticas
features = [
    'MAF[g/sec]',
    'Engine RPM[RPM]',
    'Absolute Load[%]',
    'Short Term Fuel Trim Bank 1[%]',
    'HV Battery SOC[%]',
    'HV Battery Voltage[V]',
    'Vehicle Speed[km/h]'
]

# Preprocesar y predecir
X = df[features].fillna(0)
X_scaled = scaler.transform(X)
predictions = model.predict(X_scaled)

# Identificar anomalías
df['is_anomaly'] = predictions == -1
anomalies = df[df['is_anomaly']]

print(f"Anomalías detectadas: {len(anomalies)}")
```

---

## Hallazgos Principales

### Top 5 Vehículos Críticos (5M registros)

| VehId | Trips Afectados | Severidad |
|-------|-----------------|-----------|
| 541 | 10 | Alta |
| 356 | 8 | Alta |
| 416 | 5 | Alta |
| 9 | 4 | Media-Alta |
| 126 | 4 | Media-Alta |

### Features Más Discriminantes

| Feature | % Cambio (Anomalía vs Normal) |
|---------|-------------------------------|
| Fuel Trim | +1,290% |
| Absolute Load | +183% |
| MAF | +80% |
| HV Battery SOC | +51% |
| Vehicle Speed | +12% |

### Por qué Isolation Forest?

- **No supervisado:** No requiere etiquetas de fallos
- **Escalable:** O(n log n), procesa 5M registros en 2.6 min
- **Robusto:** Maneja alto porcentaje de nulos (hasta 99%)
- **Interpretable:** decision_function() da score de anormalidad

---

## Requisitos

```bash
pip install pandas numpy scikit-learn joblib
```

---

## Entrega

La carpeta `Entrega/` contiene todo lo necesario para la entrega del proyecto:
- Scripts de análisis
- Modelo entrenado
- Resultados completos
- Documentación en PDF
- README con instrucciones

**Total:** 15 archivos, ~600 MB

---

**Elaborado por:** Jaime Alfredo Bonilla Pérez  
**Para:** Tekyrios SAS 
**Fecha:** 1 de abril de 2026

**Dataset:** https://www.kaggle.com/datasets/yashdev01/vehicle-energy-and-telemetry-dataset

---

*Fin del documento*
