import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ENTRENAMIENTO MODELO - DATASET COMPLETO")
print("="*70)
print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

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

# Procesar en chunks para no saturar memoria
chunksize = 100000
chunks = []
n_records = 0

print(f"\nCargando datos en chunks (total features: {len(features)})...")
for i, chunk in enumerate(pd.read_csv('vehicle_data.csv', chunksize=chunksize, usecols=features + ['VehId', 'Trip'])):
    n_records += len(chunk)
    print(f"  Chunk {i+1}: {len(chunk):,} registros | Total: {n_records:,}")
    chunks.append(chunk)

print(f"\nTotal de registros cargados: {n_records:,}")

# Concatenar todos los chunks
print("\nConcatenando chunks...")
df = pd.concat(chunks, ignore_index=True)
print(f"DataFrame completo: {df.shape}")

# Liberar memoria de chunks
del chunks

print("\nPreprocesando datos...")
X = df[features].copy()

# Convertir a numérico y contar nulos
null_stats = {}
for col in X.columns:
    null_count = X[col].isnull().sum()
    null_pct = null_count / len(X) * 100
    null_stats[col] = (null_count, null_pct)
    X[col] = pd.to_numeric(X[col], errors='coerce')

print("\nValores nulos por feature:")
for col, (count, pct) in null_stats.items():
    print(f"  {col}: {count:,} ({pct:.1f}%)")

# Fill con medianas
print("\nRellenando valores nulos con medianas...")
X = X.fillna(X.median())
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# Escalar
print("\nEscalando datos...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Datos escalados: {X_scaled.shape}")

# Entrenar Isolation Forest con más estimadores para dataset grande
print("\n" + "="*70)
print("ENTRENANDO ISOLATION FOREST")
print("="*70)
print(f"Registros: {n_records:,}")
print(f"Features: {len(features)}")
print(f"N_estimators: 200 (aumentado para dataset grande)")

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    max_samples=200000,  # Muestra máxima por estimador
    random_state=42,
    n_jobs=-1
)

print("\nEntrenando... (esto puede tomar varios minutos)")
import time
start_time = time.time()
model.fit(X_scaled)
train_time = time.time() - start_time
print(f"✓ Modelo entrenado en {train_time:.1f} segundos ({train_time/60:.1f} min)")

# Predecir anomalías
print("\n" + "="*70)
print("PREDICIENDO ANOMALÍAS")
print("="*70)
print("Generando predicciones...")
start_time = time.time()
predictions = model.predict(X_scaled)
anomaly_scores = model.decision_function(X_scaled)
pred_time = time.time() - start_time
print(f"✓ Predicciones generadas en {pred_time:.1f} segundos")

# Crear DataFrame de resultados
df['anomaly_score'] = anomaly_scores
df['is_anomaly'] = predictions == -1

# Resultados
n_anomalies = df['is_anomaly'].sum()
anomaly_pct = n_anomalies / len(df) * 100

print("\n" + "="*70)
print("RESULTADOS")
print("="*70)
print(f"Total de registros: {len(df):,}")
print(f"Anomalías detectadas: {n_anomalies:,}")
print(f"Porcentaje de anomalías: {anomaly_pct:.2f}%")

# Estadísticas por feature
print("\n" + "="*70)
print("ESTADÍSTICAS: Anomalías vs Normal")
print("="*70)
stats_df = pd.DataFrame({
    'Anomalía': df[df['is_anomaly']][features].mean(),
    'Normal': df[~df['is_anomaly']][features].mean(),
    'Diferencia': df[df['is_anomaly']][features].mean() - df[~df['is_anomaly']][features].mean(),
    '% Cambio': ((df[df['is_anomaly']][features].mean() - df[~df['is_anomaly']][features].mean()) / df[~df['is_anomaly']][features].mean().replace(0, np.nan)) * 100
})
print(stats_df.round(2).to_string())

# Top anomalías
print("\n" + "="*70)
print("TOP 20 ANOMALÍAS MÁS SEVERAS")
print("="*70)
top_anomalies = df[df['is_anomaly']].nlargest(20, 'anomaly_score')
print(top_anomalies[['VehId', 'Trip', 'anomaly_score']].to_string(index=False))

# Resumen por vehículo
print("\n" + "="*70)
print("TOP 20 VEHÍCULOS CON MÁS ANOMALÍAS")
print("="*70)
vehicle_summary = df[df['is_anomaly']].groupby('VehId').agg({
    'Trip': 'nunique',
    'anomaly_score': 'mean'
}).reset_index().sort_values('anomaly_score', ascending=False)
print(vehicle_summary.head(20).to_string(index=False))

# Guardar resultados
print("\n" + "="*70)
print("GUARDANDO RESULTADOS")
print("="*70)

# Guardar resultados completos
output_file = 'anomaly_results_full.csv'
print(f"Guardando resultados en {output_file}...")
df.to_csv(output_file, index=False)
print(f"✓ {output_file} guardado ({df.memory_usage(deep=True).sum() / 1024**2:.1f} MB)")

# Guardar resumen por vehículo
vehicle_summary_file = 'vehicle_anomaly_summary_full.csv'
print(f"Guardando resumen vehicular en {vehicle_summary_file}...")
vehicle_summary.to_csv(vehicle_summary_file, index=False)
print(f"✓ {vehicle_summary_file} guardado")

# Guardar modelo y scaler
import joblib
model_file = 'isolation_forest_model.pkl'
scaler_file = 'scaler.pkl'
print(f"Guardando modelo en {model_file}...")
joblib.dump(model, model_file)
print(f"✓ {model_file} guardado")
print(f"Guardando scaler en {scaler_file}...")
joblib.dump(scaler, scaler_file)
print(f"✓ {scaler_file} guardado")

# Resumen final
print("\n" + "="*70)
print("RESUMEN FINAL")
print("="*70)
print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Registros procesados: {len(df):,}")
print(f"Anomalías detectadas: {n_anomalies:,} ({anomaly_pct:.2f}%)")
print(f"Tiempo de entrenamiento: {train_time:.1f}s")
print(f"Tiempo de predicción: {pred_time:.1f}s")
print(f"Tiempo total: {train_time + pred_time:.1f}s")
print(f"\nArchivos generados:")
print(f"  - {output_file}")
print(f"  - {vehicle_summary_file}")
print(f"  - {model_file}")
print(f"  - {scaler_file}")
print("\n✓ Procesamiento completado exitosamente")
