import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Cargando datos...")
df = pd.read_csv('vehicle_data.csv', nrows=100000)
print(f"Datos cargados: {len(df)} filas")

print("\nSeleccionando features para detección de anomalías...")
features = [
    'Vehicle Speed[km/h]',
    'MAF[g/sec]',
    'Engine RPM[RPM]',
    'Absolute Load[%]',
    'OAT[DegC]',
    'Fuel Rate[L/hr]',
    'HV Battery SOC[%]',
    'HV Battery Voltage[V]',
    'HV Battery Current[A]',
    'Short Term Fuel Trim Bank 1[%]',
    'Long Term Fuel Trim Bank 1[%]',
    'Elevation Smoothed[m]',
    'Gradient',
    'Speed Limit[km/h]'
]

X = df[features].copy()
print(f"Features seleccionadas: {len(features)}")

print("\nPreprocesando datos...")
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')

X = X.fillna(X.median())
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Datos escalados: {X_scaled.shape}")

print("\nEntrenando Isolation Forest...")
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    max_samples='auto',
    random_state=42,
    n_jobs=-1
)
model.fit(X_scaled)
print("Modelo entrenado")

print("\nPrediciendo anomalías...")
predictions = model.predict(X_scaled)
anomaly_scores = model.decision_function(X_scaled)

df['anomaly_score'] = anomaly_scores
df['is_anomaly'] = predictions == -1

print(f"\nResultados:")
print(f"Total de registros: {len(df)}")
print(f"Anomalías detectadas: {df['is_anomaly'].sum()}")
print(f"Porcentaje de anomalías: {df['is_anomaly'].mean()*100:.2f}%")

print("\nTop 10 anomalías más severas:")
top_anomalies = df[df['is_anomaly']].nlargest(10, 'anomaly_score')
print(top_anomalies[['VehId', 'Trip', 'Vehicle Speed[km/h]', 'Engine RPM[RPM]', 'MAF[g/sec]', 'anomaly_score']])

print("\nGuardando resultados...")
df.to_csv('anomaly_results.csv', index=False)
print("Resultados guardados en anomaly_results.csv")

print("\nResumiendo anomalías por vehículo...")
anomaly_summary = df[df['is_anomaly']].groupby('VehId').agg({
    'Trip': 'nunique',
    'anomaly_score': 'mean'
}).reset_index().sort_values('anomaly_score', ascending=False)
print("Vehículos con más anomalías:")
print(anomaly_summary.head(10))
