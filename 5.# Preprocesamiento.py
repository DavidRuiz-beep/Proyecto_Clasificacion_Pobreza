# Preprocesamiento.py
# Preprocesamiento de datos: imputacion, encoding, escalado

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
carpeta_preprocesamiento = os.path.join(carpeta_modelo, "preprocesamiento")
os.makedirs(carpeta_preprocesamiento, exist_ok=True)

print("="*80)
print("PASO 4: PREPROCESAMIENTO DE DATOS")
print("="*80)

# ============================================
# 1. CARGAR DATOS DE ENTRENAMIENTO (SOLO PARA AJUSTAR)
# ============================================
print("\n1. CARGANDO DATOS DE ENTRENAMIENTO...")
X_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "X_train.csv"))
y_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "y_train.csv")).squeeze()

print(f"   X_train original: {X_train.shape}")
print(f"   y_train: {y_train.shape}")

# ============================================
# 2. IDENTIFICAR TIPOS DE VARIABLES
# ============================================
print("\n2. IDENTIFICANDO TIPOS DE VARIABLES...")

variables_numericas = ['num_personas', 'acceso_servicios', 'num_ocupados', 'num_desocupados', 'hogar_con_desempleo']
variables_categoricas = ['nivel_educativo', 'material_pisos', 'material_paredes']

print(f"   Variables numericas: {variables_numericas}")
print(f"   Variables categoricas: {variables_categoricas}")

# ============================================
# 3. IMPUTACION DE VALORES NULOS (SOLO CON MEDIA/MODA DE ENTRENAMIENTO)
# ============================================
print("\n3. IMPUTACION DE VALORES NULOS...")

# Guardar valores de imputacion para usarlos en test
imputacion_params = {}

# Para variables numericas: usar mediana
for var in variables_numericas:
    mediana = X_train[var].median()
    imputacion_params[var] = mediana
    X_train[var] = X_train[var].fillna(mediana)
    print(f"   {var}: imputado con mediana = {mediana:.2f}")

# Para variables categoricas: usar moda
for var in variables_categoricas:
    moda = X_train[var].mode()[0]
    imputacion_params[var] = moda
    X_train[var] = X_train[var].fillna(moda)
    print(f"   {var}: imputado con moda = '{moda}'")

# Verificar que no quedan nulos
nulos_restantes = X_train.isnull().sum().sum()
print(f"\n   Valores nulos restantes en X_train: {nulos_restantes}")

# ============================================
# 4. ENCODING DE VARIABLES CATEGORICAS
# ============================================
print("\n4. ENCODING DE VARIABLES CATEGORICAS...")

# Guardar encoders para usarlos en test
encoders = {}

for var in variables_categoricas:
    le = LabelEncoder()
    X_train[var] = le.fit_transform(X_train[var])
    encoders[var] = le
    print(f"   {var}: {len(le.classes_)} categorias codificadas")
    print(f"      Mapeo: {dict(zip(le.classes_, range(len(le.classes_))))}")

# ============================================
# 5. ESCALADO DE VARIABLES NUMERICAS
# ============================================
print("\n5. ESCALADO DE VARIABLES NUMERICAS...")

scaler = StandardScaler()
X_train[variables_numericas] = scaler.fit_transform(X_train[variables_numericas])

print(f"   Variables escaladas: {variables_numericas}")
print(f"   Medias despues del escalado: {X_train[variables_numericas].mean().round(2).tolist()}")
print(f"   Desvias despues del escalado: {X_train[variables_numericas].std().round(2).tolist()}")

# ============================================
# 6. GUARDAR PARAMETROS DE PREPROCESAMIENTO
# ============================================
print("\n6. GUARDANDO PARAMETROS DE PREPROCESAMIENTO...")

# Guardar imputacion
with open(os.path.join(carpeta_preprocesamiento, "imputacion_params.pkl"), 'wb') as f:
    pickle.dump(imputacion_params, f)

# Guardar encoders
with open(os.path.join(carpeta_preprocesamiento, "encoders.pkl"), 'wb') as f:
    pickle.dump(encoders, f)

# Guardar scaler
with open(os.path.join(carpeta_preprocesamiento, "scaler.pkl"), 'wb') as f:
    pickle.dump(scaler, f)

print(f"   Parametros guardados en: {carpeta_preprocesamiento}")

# ============================================
# 7. APLICAR PREPROCESAMIENTO A DATOS DE PRUEBA
# ============================================
print("\n7. APLICANDO PREPROCESAMIENTO A DATOS DE PRUEBA...")

# Cargar datos de prueba
X_test = pd.read_csv(os.path.join(carpeta_modelo, "test", "X_test.csv"))
y_test = pd.read_csv(os.path.join(carpeta_modelo, "test", "y_test.csv")).squeeze()

print(f"   X_test original: {X_test.shape}")

# Aplicar imputacion (usando parametros de entrenamiento)
for var in variables_numericas:
    X_test[var] = X_test[var].fillna(imputacion_params[var])

for var in variables_categoricas:
    X_test[var] = X_test[var].fillna(imputacion_params[var])

# Aplicar encoding (usando los encoders de entrenamiento)
for var in variables_categoricas:
    # Manejar categorias no vistas
    X_test[var] = X_test[var].apply(lambda x: x if x in encoders[var].classes_ else encoders[var].classes_[0])
    X_test[var] = encoders[var].transform(X_test[var])

# Aplicar escalado (usando scaler de entrenamiento)
X_test[variables_numericas] = scaler.transform(X_test[variables_numericas])

print(f"   X_test preprocesado: {X_test.shape}")
print(f"   Valores nulos en X_test: {X_test.isnull().sum().sum()}")

# ============================================
# 8. GUARDAR DATOS PREPROCESADOS
# ============================================
print("\n8. GUARDANDO DATOS PREPROCESADOS...")

# Guardar entrenamiento preprocesado
X_train.to_csv(os.path.join(carpeta_modelo, "train", "X_train_preprocesado.csv"), index=False)
y_train.to_csv(os.path.join(carpeta_modelo, "train", "y_train_preprocesado.csv"), index=False)

# Guardar prueba preprocesada
X_test.to_csv(os.path.join(carpeta_modelo, "test", "X_test_preprocesado.csv"), index=False)
y_test.to_csv(os.path.join(carpeta_modelo, "test", "y_test_preprocesado.csv"), index=False)

print(f"   Datos de entrenamiento preprocesados guardados")
print(f"   Datos de prueba preprocesados guardados")

# ============================================
# 9. RESUMEN DEL PASO 4
# ============================================
print("\n" + "="*80)
print("RESUMEN DEL PASO 4")
print("="*80)

print(f"""
PREPROCESAMIENTO COMPLETADO:

IMPUTACION DE NULOS:
   - Numericas: mediana
   - Categoricas: moda

ENCODING:
   - Metodo: LabelEncoder
   - Variables codificadas: {variables_categoricas}

ESCALADO:
   - Metodo: StandardScaler
   - Variables escaladas: {variables_numericas}

ARCHIVOS GENERADOS:
   Parametros:
      - {os.path.join(carpeta_preprocesamiento, 'imputacion_params.pkl')}
      - {os.path.join(carpeta_preprocesamiento, 'encoders.pkl')}
      - {os.path.join(carpeta_preprocesamiento, 'scaler.pkl')}
   
   Datos preprocesados:
      - {os.path.join(carpeta_modelo, 'train', 'X_train_preprocesado.csv')}
      - {os.path.join(carpeta_modelo, 'train', 'y_train_preprocesado.csv')}
      - {os.path.join(carpeta_modelo, 'test', 'X_test_preprocesado.csv')}
      - {os.path.join(carpeta_modelo, 'test', 'y_test_preprocesado.csv')}

VERIFICACION:
   - X_train preprocesado: {X_train.shape}
   - X_test preprocesado: {X_test.shape}
   - No hay fugas de informacion: El preprocesamiento se ajusto SOLO con train
""")

print("="*80)
print("PASO 4 COMPLETADO CON EXITO")
print("="*80)

print("\nVista previa de X_train preprocesado (primeras 3 filas):")
print(X_train.head(3))

print("\nEstadisticas de X_train preprocesado:")
print(X_train.describe().round(2))