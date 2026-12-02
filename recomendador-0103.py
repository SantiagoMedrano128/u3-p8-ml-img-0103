import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# Santiago Medrano Segundo NC 0103
print("Santiago Medrano Segundo NC 0103")

# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 41: Segmentación de estudiantes universitarios por hábitos de estudio
datos_estudiantes = {
    "Alumno_ID": [f"ALU-{i:03d}" for i in range(1, 13)],
    "Horas_Estudio_Sem": [2, 3, 1, 3, 25, 28, 24, 30, 12, 14, 11, 13],
    "Promedio_Calif": [5.8, 6.2, 5.5, 6.0, 9.6, 9.8, 9.5, 9.9, 8.0, 8.2, 7.8, 8.1],
    "Perfil_Academico": [
        "Riesgo Reprobación", "Rezago", "Riesgo Reprobación", "Rezago",
        "Excelencia", "Becario", "Excelencia", "Becario",
        "Regular", "Cumplido", "Regular", "Cumplido"
    ]
}

df = pd.DataFrame(datos_estudiantes)
df.to_csv("datos/estudiantes_habitos.csv", index=False)
print("--- DATOS ORIGINALES DE ESTUDIANTES ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Horas_Estudio_Sem", "Promedio_Calif"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de estudiantes
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada estudiante a un segmento (sin borrar Perfil_Academico)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- Segmentación de estudiantes universitarios por hábitos de estudio ---")
print(df[["Alumno_ID", "Horas_Estudio_Sem", "Promedio_Calif", "Perfil_Academico", "Segmento"]])

# Diccionario de recomendaciones estratégicas por segmento detectado
# (Con random_state=42: 0 = Riesgo/Rezago, 1 = Excelencia/Becario, 2 = Regular/Cumplido)
catalogo_recomendaciones = {
    0: "Tutorías Individualizadas, Taller de Hábitos de Estudio y Seguimiento Psicopedagógico",
    1: "Postulación a Becas de Excelencia, Proyectos de Investigación y Movilidad Internacional",
    2: "Talleres de Técnicas Avanzadas, Grupos de Estudio Colaborativo y Mentoría entre Pares"
}

# Mapeamos la recomendación según el segmento asignado
df["Accion_Recomendada"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN ACADÉMICA ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Alumno {fila['Alumno_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Accion_Recomendada']}")

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Horas_Estudio_Sem",
    y="Promedio_Calif",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Estudiantes para Recomendación Académica", fontsize=14)
plt.xlabel("Horas de Estudio por Semana", fontsize=11)
plt.ylabel("Promedio de Calificaciones", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Santiago Medrano Segundo NC 0103")
