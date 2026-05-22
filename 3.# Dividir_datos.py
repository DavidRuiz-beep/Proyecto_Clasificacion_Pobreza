# Dividir_datos.py
# Division de datos en entrenamiento (80%) y prueba (20%) con estratificacion

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")

# Crear subcarpetas para datos de entrenamiento y prueba
os.makedirs(os.path.join(carpeta_modelo, "train"), exist_ok=True)
os.makedirs(os.path.join(carpeta_modelo, "test"), exist_ok=True)

print("="*80)
print("PASO 2: DIVIDIR DATOS EN ENTRENAMIENTO Y PRUEBA")
print("="*80)

# ============================================
# 1. CARGAR X y y
# ============================================
print("\n1. CARGANDO X y y...")
X = pd.read_csv(os.path.join(carpeta_modelo, "X_datos.csv"))
y = pd.read_csv(os.path.join(carpeta_modelo, "y_datos.csv")).squeeze()  # Convertir a Series

print(f"   X: {X.shape}")
print(f"   y: {y.shape}")
print(f"   Distribucion original de y:")
print(f"      Clase 0 (No pobre): {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)")
print(f"      Clase 1 (Pobre): {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)")

# ============================================
# 2. DIVIDIR CON ESTRATIFICACION
# ============================================
print("\n2. DIVIDIENDO DATOS (80% entrenamiento, 20% prueba)...")

# Division estratificada para mantener proporcion de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Mantiene la misma proporcion de clases
)

print(f"\n   Datos de ENTRENAMIENTO (80%):")
print(f"      X_train: {X_train.shape}")
print(f"      y_train: {y_train.shape}")
print(f"      Clase 0: {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.1f}%)")
print(f"      Clase 1: {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.1f}%)")

print(f"\n   Datos de PRUEBA (20%):")
print(f"      X_test: {X_test.shape}")
print(f"      y_test: {y_test.shape}")
print(f"      Clase 0: {(y_test == 0).sum():,} ({(y_test == 0).mean()*100:.1f}%)")
print(f"      Clase 1: {(y_test == 1).sum():,} ({(y_test == 1).mean()*100:.1f}%)")

# Verificar que las proporciones se mantuvieron
print(f"\n   Verificacion de estratificacion:")
print(f"      Proporcion original - Clase 1: {y.mean()*100:.1f}%")
print(f"      Proporcion train - Clase 1: {y_train.mean()*100:.1f}%")
print(f"      Proporcion test - Clase 1: {y_test.mean()*100:.1f}%")

# ============================================
# 3. GUARDAR DATOS DE ENTRENAMIENTO Y PRUEBA
# ============================================
print("\n3. GUARDANDO DATOS...")

# Guardar entrenamiento
X_train.to_csv(os.path.join(carpeta_modelo, "train", "X_train.csv"), index=False, encoding='utf-8-sig')
y_train.to_csv(os.path.join(carpeta_modelo, "train", "y_train.csv"), index=False, encoding='utf-8-sig')

# Guardar prueba
X_test.to_csv(os.path.join(carpeta_modelo, "test", "X_test.csv"), index=False, encoding='utf-8-sig')
y_test.to_csv(os.path.join(carpeta_modelo, "test", "y_test.csv"), index=False, encoding='utf-8-sig')

print(f"   Datos de entrenamiento guardados en: {os.path.join(carpeta_modelo, 'train')}")
print(f"   Datos de prueba guardados en: {os.path.join(carpeta_modelo, 'test')}")

# ============================================
# 4. RESUMEN DEL PASO 2
# ============================================
print("\n" + "="*80)
print("RESUMEN DEL PASO 2")
print("="*80)

print(f"""
DIVISION DE DATOS:

TOTAL DE REGISTROS: {len(X):,}
   - Entrenamiento (80%): {len(X_train):,} registros
   - Prueba (20%): {len(X_test):,} registros

DISTRIBUCION DE CLASES:

   ORIGINAL:
      - No pobre (0): {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)
      - Pobre (1): {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)

   ENTRENAMIENTO:
      - No pobre (0): {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.1f}%)
      - Pobre (1): {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.1f}%)

   PRUEBA:
      - No pobre (0): {(y_test == 0).sum():,} ({(y_test == 0).mean()*100:.1f}%)
      - Pobre (1): {(y_test == 1).sum():,} ({(y_test == 1).mean()*100:.1f}%)

ARCHIVOS GENERADOS:
   Entrenamiento:
      - {os.path.join(carpeta_modelo, 'train', 'X_train.csv')}
      - {os.path.join(carpeta_modelo, 'train', 'y_train.csv')}
   Prueba:
      - {os.path.join(carpeta_modelo, 'test', 'X_test.csv')}
      - {os.path.join(carpeta_modelo, 'test', 'y_test.csv')}
""")

print("="*80)
print("PASO 2 COMPLETADO CON EXITO")
print("="*80)

# Mostrar primeras filas para verificacion
print("\nVista previa de X_train (primeras 3 filas):")
print(X_train.head(3))

print("\nVista previa de y_train (primeros 10 valores):")
print(y_train.head(10).values)