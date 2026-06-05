import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Cargando datos...")
df = pd.read_csv('vehicle_data.csv', nrows=100000)
print(f"Datos cargados: {len(df)} filas")
print(f"Total de columnas: {len(df.columns)}")

# Seleccionar todas las features numéricas
print("\nIdentificando features numéricas...")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Excluir identificadores
exclude = ['DayNum', 'VehId', 'Trip', 'Timestamp(ms)']
features = [c for c in numeric_cols if c not in exclude]

print(f"Features numéricas seleccionadas: {len(features)}")
print("\nFeatures:")
for i, f in enumerate(features, 1):
    print(f"  {i}. {f}")

X = df[features].copy()
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# Calcular porcentaje de valores no nulos antes de fill
null_pct = X.isnull().mean() * 100
X = X.fillna(0)

print("\n" + "="*70)
print("METODO 1: Feature Importance con Isolation Forest + Random Forest")
print("="*70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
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

print("\nImportancia de features:")
print(importance_df.to_string(index=False))

print("\n" + "="*70)
print("METODO 2: Standard Deviation (Variabilidad)")
print("="*70)

std_df = pd.DataFrame({
    'Feature': features,
    'StdDev': X.std(),
    'Mean': X.mean(),
    'Null_Pct': null_pct.values
}).sort_values('StdDev', ascending=False)

print("\nVariabilidad de features:")
print(std_df.to_string(index=False))

print("\n" + "="*70)
print("METODO 3: Correlación con anomalías")
print("="*70)

correlation_df = pd.DataFrame({
    'Feature': features,
    'Correlation': [np.corrcoef(X_scaled[:, i], anomaly_labels)[0, 1] for i in range(len(features))]
}).sort_values('Correlation', key=abs, ascending=False)

print("\nCorrelación con etiquetas de anomalía:")
print(correlation_df.to_string(index=False))

print("\n" + "="*70)
print("RANKING FINAL (Score Combinado)")
print("="*70)

# Normalizar scores
importance_norm = importance_df.set_index('Feature')['Importance']
std_norm = std_df.set_index('Feature')['StdDev'] / std_df.set_index('Feature')['StdDev'].max()
corr_norm = correlation_df.set_index('Feature')['Correlation'].abs()

combined_score = (importance_norm + std_norm + corr_norm) / 3

final_ranking = pd.DataFrame({
    'Feature': features,
    'Combined_Score': combined_score.values,
    'Importance': importance_norm.values,
    'StdDev_Norm': std_norm.values,
    'Correlation_Abs': corr_norm.values
}).sort_values('Combined_Score', ascending=False)

print("\nRanking completo:")
print(final_ranking.to_string(index=False))

print("\n" + "="*70)
print("TOP 10 Features más relevantes")
print("="*70)
print(final_ranking.head(10)[['Feature', 'Combined_Score']].to_string(index=False))

# Guardar resultados
final_ranking.to_csv('feature_importance_all.csv', index=False)
print("\nResultados guardados en: feature_importance_all.csv")
