import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
import warnings
warnings.filterwarnings('ignore')

print("Cargando datos...")
df = pd.read_csv('vehicle_data.csv', nrows=100000)
print(f"Datos cargados: {len(df)} filas")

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
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0)

print("\n" + "="*60)
print("METODO 1: Feature Importance con Isolation Forest")
print("="*60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso_forest.fit(X_scaled)

anomaly_labels = iso_forest.predict(X_scaled)
anomaly_labels = (anomaly_labels == -1).astype(int)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_scaled, anomaly_labels)

importances = rf.feature_importances_
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nImportancia de features para detectar anomalías:")
print(importance_df.to_string(index=False))

print("\n" + "="*60)
print("METODO 2: Standard Deviation (Variabilidad)")
print("="*60)

std_df = pd.DataFrame({
    'Feature': features,
    'StdDev': X.std(),
    'Mean': X.mean(),
    'CV': X.std() / X.mean().replace(0, np.nan)
}).sort_values('StdDev', ascending=False)

print("\nVariabilidad de features:")
print(std_df.to_string(index=False))

print("\n" + "="*60)
print("METODO 3: Correlación con anomalías")
print("="*60)

correlation_df = pd.DataFrame({
    'Feature': features,
    'Correlation': [np.corrcoef(X_scaled[:, i], anomaly_labels)[0, 1] for i in range(len(features))]
}).sort_values('Correlation', key=abs, ascending=False)

print("\nCorrelación con etiquetas de anomalía:")
print(correlation_df.to_string(index=False))

print("\n" + "="*60)
print("RESUMEN: Top 5 Features más relevantes")
print("="*60)

combined_score = (
    importance_df['Importance'].values + 
    (std_df.set_index('Feature')['StdDev'].values / std_df.set_index('Feature')['StdDev'].max()) +
    (correlation_df.set_index('Feature')['Correlation'].abs().values)
) / 3

final_ranking = pd.DataFrame({
    'Feature': features,
    'Combined_Score': combined_score
}).sort_values('Combined_Score', ascending=False)

print("\nRanking final de features:")
print(final_ranking.to_string(index=False))

print("\n" + "="*60)
print("RECOMENDACION")
print("="*60)
top_features = final_ranking.head(5)['Feature'].tolist()
print(f"\nFeatures más relevantes: {', '.join(top_features)}")
