import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# 1. Cargar el dataset
df = pd.read_csv("sensores_planta.csv")

# 2. Eliminar filas incompletas
df = df.dropna()

# 3. Comprobar que estén las columnas necesarias
columnas_requeridas = [
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
    "estado",
]

if not all(columna in df.columns for columna in columnas_requeridas):
    raise ValueError(
        f"El CSV debe contener estas columnas: {columnas_requeridas}"
    )

# 4. Separar las variables de entrada (X) y el resultado objetivo (y)
X = df[
    [
        "temperatura_c",
        "vibracion_mms",
        "horas_operacion",
        "presion_psi",
    ]
]
y = df["estado"]

# 5. Dividir los datos: 80 % entrenamiento y 20 % prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# 6. Entrenar el clasificador Random Forest
modelo = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

modelo.fit(X_train, y_train)

# 7. Evaluar la precisión con los datos de prueba
predicciones = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones)

print(f"Registros utilizados: {len(df)}")
print(f"Precisión del modelo: {precision:.2f}")

# 8. Guardar el modelo entrenado
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("Modelo guardado como modelo_mantenimiento.pkl")