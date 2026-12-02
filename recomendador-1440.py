# Marco Morquecho NC 1440 Numero de lista 43
# Ejercicio 43: Perfiles de uso de biblioteca universitaria
# Algoritmo: K-Means
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ------------------------------------------------------------
# PASO 1. Crear la carpeta de datos
# ------------------------------------------------------------
os.makedirs("datos", exist_ok=True)

# ------------------------------------------------------------
# PASO 2. Datos de biblioteca
# Se incluyen los 12 datos originales y 6 estudiantes nuevos.
# ------------------------------------------------------------
datos_biblioteca = {
    "Matricula_ID": [f"MAT-{i:03d}" for i in range(1, 19)],
    "Libros_Prestados_Sem": [
        0, 1, 0, 1, 18, 22, 20, 25, 6, 8, 5, 7,
        2, 12, 28, 3, 16, 10
    ],
    "Horas_Sala_Lectura": [
        1, 2, 1, 2, 45, 50, 48, 55, 15, 18, 14, 16,
        4, 30, 60, 8, 38, 25
    ],
    "Carrera": [
        "Diseño", "Deportes", "Artes", "Diseño",
        "Medicina", "Derecho", "Investigación", "Medicina",
        "Ingeniería", "Sistemas", "Economía", "Ingeniería",
        "Artes", "Derecho", "Medicina", "Deportes",
        "Sistemas", "Investigación"
    ]
}

df = pd.DataFrame(datos_biblioteca)

# Guardamos el archivo CSV para tener los datos de la práctica.
df.to_csv("datos/compras_clientes.csv", index=False, encoding="utf-8-sig")

print("\\n--- DATOS DE BIBLIOTECA ---")
print(df.to_string(index=False))

# ------------------------------------------------------------
# PASO 3. Seleccionar y escalar los datos numericos
# ------------------------------------------------------------
X = df[["Libros_Prestados_Sem", "Horas_Sala_Lectura"]]

escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)

# ------------------------------------------------------------
# PASO 4. Entrenar K-Means con 4 grupos
# ------------------------------------------------------------
modelo_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\\n--- ESTUDIANTES AGRUPADOS ---")
print(df[[
    "Matricula_ID", "Libros_Prestados_Sem",
    "Horas_Sala_Lectura", "Segmento"
]].to_string(index=False))

# ------------------------------------------------------------
# PASO 5. Crear perfiles y recomendaciones
# Los numeros de cluster son asignados por K-Means.
# Ordenamos sus centros por actividad para darles un nombre.
# ------------------------------------------------------------
centros_originales = escalador.inverse_transform(modelo_kmeans.cluster_centers_)

# Actividad general aproximada de cada centro:
# libros + horas de lectura.
actividad = centros_originales[:, 0] + centros_originales[:, 1]
orden_segmentos = actividad.argsort()

perfiles = [
    ("Uso ocasional", "Recomendar una visita guiada y libros introductorios."),
    ("Uso moderado", "Recomendar clubes de lectura y préstamo de libros populares."),
    ("Lectura frecuente", "Recomendar novelas, material de consulta y más tiempo de lectura."),
    ("Uso intensivo", "Recomendar bases de datos académicas y espacios de investigación.")
]

recomendaciones = {}

for posicion, segmento in enumerate(orden_segmentos):
    nombre, recomendacion = perfiles[posicion]
    recomendaciones[int(segmento)] = (nombre, recomendacion)

df["Perfil"] = df["Segmento"].map(
    lambda segmento: recomendaciones[int(segmento)][0]
)
df["Recomendacion"] = df["Segmento"].map(
    lambda segmento: recomendaciones[int(segmento)][1]
)

print("\\n--- RECOMENDACIONES AUTOMATICAS ---")
for _, fila in df.iterrows():
    print(
        fila["Matricula_ID"], "->",
        fila["Perfil"], "|",
        fila["Recomendacion"]
    )

# ------------------------------------------------------------
# PASO 6. Graficar los 4 segmentos
# ------------------------------------------------------------
plt.figure(figsize=(9, 6))

for segmento in sorted(df["Segmento"].unique()):
    grupo = df[df["Segmento"] == segmento]
    nombre = recomendaciones[int(segmento)][0]

    plt.scatter(
        grupo["Libros_Prestados_Sem"],
        grupo["Horas_Sala_Lectura"],
        s=100,
        label=nombre
    )

plt.title("Perfiles de uso de biblioteca - K-Means")
plt.xlabel("Libros prestados por semana")
plt.ylabel("Horas en sala de lectura")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("datos/segmentos_biblioteca.png", dpi=150)
plt.show()

# ------------------------------------------------------------
# PASO 7. Recomendar perfil a un estudiante nuevo
# ------------------------------------------------------------
def recomendar_estudiante():
    print("\\n--- NUEVO ESTUDIANTE ---")
    libros = float(input("Libros prestados por semana: "))
    horas = float(input("Horas en sala de lectura: "))

    datos_nuevos = escalador.transform([[libros, horas]])
    segmento_nuevo = int(modelo_kmeans.predict(datos_nuevos)[0])

    nombre, recomendacion = recomendaciones[segmento_nuevo]

    print("\\nSegmento asignado:", segmento_nuevo)
    print("Perfil:", nombre)
    print("Recomendacion:", recomendacion)

# ------------------------------------------------------------
# PASO 8. Ejecutar la recomendacion interactiva
# ------------------------------------------------------------
recomendar_estudiante()

print("Marco morquecho NC 1440")