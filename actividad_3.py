import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score

np.random.seed(42)
n_samples = 1000

data = {
    'fixed_acidity': np.random.normal(8.32, 1.74, n_samples),
    'volatile_acidity': np.random.normal(0.53, 0.18, n_samples),
    'citric_acid': np.random.normal(0.27, 0.19, n_samples),
    'residual_sugar': np.random.normal(2.54, 1.41, n_samples),
    'chlorides': np.random.normal(0.09, 0.05, n_samples),
    'free_sulfur_dioxide': np.random.normal(15.87, 10.46, n_samples),
    'total_sulfur_dioxide': np.random.normal(46.47, 32.90, n_samples),
    'density': np.random.normal(0.997, 0.002, n_samples),
    'pH': np.random.normal(3.31, 0.15, n_samples),
    'sulphates': np.random.normal(0.66, 0.17, n_samples),
    'alcohol': np.random.normal(10.42, 1.07, n_samples)
}

quality = (
    5 + 
    0.3 * (data['alcohol'] - 10) +
    -2.0 * (data['volatile_acidity'] - 0.5) +
    1.0 * (data['citric_acid'] - 0.25) +
    -0.5 * (data['pH'] - 3.3) +
    0.8 * (data['sulphates'] - 0.65) +
    np.random.normal(0, 0.5, n_samples)
)

quality = np.clip(quality, 3, 9)
quality = np.round(quality).astype(int)

df = pd.DataFrame(data)
df['quality'] = quality

print("Dataset cargado:", df.shape)
print("Valores faltantes:", df.isnull().sum().sum())

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print(f"Características: {X.shape}")
print(f"Variable objetivo: {y.shape}")

print("Regresion")

## Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

## Crear y entrenar modelo
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train, y_train)

## Predicciones y metricas
y_pred_reg = rf_reg.predict(X_test)
mse = mean_squared_error(y_test, y_pred_reg)
r2 = r2_score(y_test, y_pred_reg)

print(f"MSE: {mse:.4f}")
print(f"R²: {r2:.4f}")

print("CLASIFICACION")

## Convertir a categorias
## (Bajo: 3-5, Medio: 6, Alto: 7-9)
def categorizar(valor):
    if valor <= 5:
        return 'Bajo'
    elif valor == 6:
        return 'Medio'
    else:
        return 'Alto'

y_cat = y.apply(categorizar)
print("Distribuccion de categorias:")
print(y_cat.value_counts())

## Dividir datos para clasificación
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cat, test_size=0.2, random_state=42)

## CREAR Y ENTRENAR UN MODELO
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_c, y_train_c)

## PREDICCIONES Y METRICAS
y_pred_clf = rf_clf.predict(X_test_c)
accuracy = accuracy_score(y_test_c, y_pred_clf)
precision = precision_score(y_test_c, y_pred_clf, average='weighted')
recall = recall_score(y_test_c, y_pred_clf, average='weighted')
f1 = f1_score(y_test_c, y_pred_clf, average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

##RESUMEN##
print("RESUMEN")
print("REGRESION:")
print(f"  MSE: {mse:.4f}")
print(f"  R²: {r2:.4f}")
print("CLASIFICACION:")
print(f"  Accuracy: {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall: {recall:.4f}")
print(f"  F1-Score: {f1:.4f}")

## CREAR EL GRAFICO ##
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

## GRAFICO DE METRICA DE REGRESION##
reg_metrics = ['MSE', 'R²']
reg_values = [mse, r2]
colors1 = ['red', 'blue']
ax1.bar(reg_metrics, reg_values, color=colors1, alpha=0.7)
ax1.set_title('Métricas de Regresión')
ax1.set_ylabel('Valores')
for i, v in enumerate(reg_values):
    ax1.text(i, v + max(reg_values) * 0.01, f'{v:.4f}', ha='center', va='bottom')

## GRAFICA ##
clf_metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
clf_values = [accuracy, precision, recall, f1]
colors2 = ['green', 'orange', 'purple', 'brown']
ax2.bar(clf_metrics, clf_values, color=colors2, alpha=0.7)
ax2.set_title('Métricas de Clasificación')
ax2.set_ylabel('Valores')
ax2.set_ylim(0, 1)
for i, v in enumerate(clf_values):
    ax2.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()