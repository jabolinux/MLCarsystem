import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("DETECCION DE ANOMALIAS - Features Críticas")
print("="*60)

print("\nCargando datos...")
df = pd.read_csv('vehicle_data.csv', nrows=100000)
print(f"Datos cargados: {len(df)} filas")

# Features críticas para funcionamiento vehicular
features = [
    'MAF[g/sec]',
    'Engine RPM[RPM]', 
    'Absolute Load[%]',
    'Short Term Fuel Trim Bank 1[%]',
    'HV Battery SOC[%]',
    'HV Battery Voltage[V]',
    'Vehicle Speed[km/h]'
]

print(f"\nFeatures seleccionadas: {len(features)}")
for i, f in enumerate(features, 1):
    print(f"  {i}. {f}")

X = df[features].copy()
print(f"\nPreprocesando datos...")

for col in X.columns:
    null_count = X[col].isnull().sum()
    null_pct = null_count / len(X) * 100
    print(f"  {col}: {null_count} nulos ({null_pct:.1f}%)")
    X[col] = pd.to_numeric(X[col], errors='coerce')

X = X.fillna(X.median())
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\nDatos escalados: {X_scaled.shape}")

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

print(f"\n{'='*60}")
print("RESULTADOS")
print(f"{'='*60}")
print(f"Total de registros: {len(df):,}")
print(f"Anomalías detectadas: {df['is_anomaly'].sum():,}")
print(f"Porcentaje de anomalías: {df['is_anomaly'].mean()*100:.2f}%")

print(f"\nTop 10 anomalías más severas:")
top_anomalies = df[df['is_anomaly']].nlargest(10, 'anomaly_score')
cols_to_show = ['VehId', 'Trip'] + features + ['anomaly_score']
print(top_anomalies[cols_to_show].to_string(index=False))

print("\nGuardando resultados...")
df.to_csv('anomaly_results_critical.csv', index=False)
print("Resultados guardados en: anomaly_results_critical.csv")

print(f"\n{'='*60}")
print("RESUMEN POR VEHÍCULO")
print(f"{'='*60}")
anomaly_summary = df[df['is_anomaly']].groupby('VehId').agg({
    'Trip': 'nunique',
    'anomaly_score': 'mean'
}).reset_index().sort_values('anomaly_score', ascending=False)
print("Vehículos con más anomalías:")
print(anomaly_summary.head(15).to_string(index=False))

print(f"\n{'='*60}")
print("ESTADÍSTICAS DE FEATURES EN ANOMALÍAS")
print(f"{'='*60}")
anomaly_stats = df[df['is_anomaly']][features].describe()
normal_stats = df[~df['is_anomaly']][features].describe()

print("\nAnomalías vs Normal (media):")
comparison = pd.DataFrame({
    'Anomalía': df[df['is_anomaly']][features].mean(),
    'Normal': df[~df['is_anomaly']][features].mean(),
    'Diferencia': df[df['is_anomaly']][features].mean() - df[~df['is_anomaly']][features].mean()
}).round(2)
print(comparison.to_string())
