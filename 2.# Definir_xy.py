# Definir_xy.py
# Definicion de variables para modelo de clasificacion de pobreza

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
archivo = os.path.join(ruta_base, "GEIH_2023_2024_2025_unificada.csv")

# Crear carpeta para resultados
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
os.makedirs(carpeta_modelo, exist_ok=True)

print("="*80)
print("PASO 1: DEFINIR X (CARACTERISTICAS) y y (VARIABLE OBJETIVO)")
print("="*80)

# 1. CARGAR DATOS

print("\n1. CARGANDO DATOS...")
df = pd.read_csv(archivo)
print(f"   Total hogares: {len(df):,}")
print(f"   Variables: {len(df.columns)}")

# 2. FILTRAR HOGARES CON INGRESO VALIDO

print("\n2. FILTRANDO HOGARES CON INGRESO VALIDO...")
df_original_len = len(df)
df = df[df['ingreso_per_capita'] > 0].copy()
print(f"   Hogares con ingreso valido: {len(df):,}")
print(f"   Hogares sin ingreso eliminados: {df_original_len - len(df):,}")

# 3. DEFINIR VARIABLE OBJETIVO (y) - POBREZA

print("\n3. DEFINICION DE VARIABLE OBJETIVO (y)...")

# Linea de pobreza para Colombia (2024-2025)

LINEA_POBREZA = 435000

# Crear variable objetivo: 1 = Pobre, 0 = No pobre

df['pobre'] = (df['ingreso_per_capita'] < LINEA_POBREZA).astype(int)

pobres = df['pobre'].sum()
no_pobres = len(df) - pobres

print(f"   Linea de pobreza: ${LINEA_POBREZA:,.0f} por persona/mes")
print(f"   Hogares en pobreza (1): {pobres:,} ({pobres/len(df)*100:.1f}%)")
print(f"   Hogares no pobres (0): {no_pobres:,} ({no_pobres/len(df)*100:.1f}%)")

# Verificar balance de clases

print(f"\n   Distribucion de clases:")
print(f"   - Clase 0 (No pobre): {no_pobres/len(df)*100:.1f}%")
print(f"   - Clase 1 (Pobre): {pobres/len(df)*100:.1f}%")

if pobres/len(df) < 0.3 or pobres/len(df) > 0.7:
    print("   ADVERTENCIA: Las clases estan desbalanceadas")
    print("   Se aplicaran tecnicas de balanceo mas adelante")

# 4. DEFINIR VARIABLES CARACTERISTICAS (X)

print("\n4. DEFINICION DE VARIABLES CARACTERISTICAS (X)...")

# Seleccion de variables predictoras

variables_predictoras = [
    'num_personas',
    'acceso_servicios',
    'num_ocupados',
    'num_desocupados',
    'hogar_con_desempleo',
    'nivel_educativo',
    'material_pisos',
    'material_paredes'
]

# Verificar cuales variables existen

variables_existentes = [var for var in variables_predictoras if var in df.columns]
variables_faltantes = [var for var in variables_predictoras if var not in df.columns]

print(f"\n   Variables predictoras encontradas:")
for var in variables_existentes:
    print(f"      - {var}")

if variables_faltantes:
    print(f"\n   Variables no encontradas (seran omitidas):")
    for var in variables_faltantes:
        print(f"      - {var}")

# 5. CREAR X y y

print("\n5. CREANDO X (CARACTERISTICAS) y y (OBJETIVO)...")

y = df['pobre'].copy()
X = df[variables_existentes].copy()

print(f"\n   X (caracteristicas):")
print(f"      Forma: {X.shape}")
print(f"      Variables: {list(X.columns)}")

print(f"\n   y (objetivo):")
print(f"      Forma: {y.shape}")
print(f"      Valores unicos: {y.unique()}")
print(f"      Distribucion: 0={no_pobres}, 1={pobres}")

# 6. ANALISIS RAPIDO DE VARIABLES

print("\n6. ANALISIS RAPIDO DE VARIABLES PREDICTORAS...")

# Variables numericas

vars_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
print(f"\n   Variables numericas ({len(vars_numericas)}):")
for var in vars_numericas:
    print(f"      - {var}: media={X[var].mean():.2f}, std={X[var].std():.2f}")

# Variables categoricas

vars_categoricas = X.select_dtypes(include=['object']).columns.tolist()
print(f"\n   Variables categoricas ({len(vars_categoricas)}):")
for var in vars_categoricas:
    print(f"      - {var}: {X[var].nunique()} categorias")
    print(f"        Ejemplo: {dict(X[var].value_counts().head(3))}")

# 7. VALORES NULOS

print("\n7. VERIFICANDO VALORES NULOS...")

nulos = X.isnull().sum()
nulos = nulos[nulos > 0]

if len(nulos) > 0:
    print(f"\n   Variables con valores nulos:")
    for var, count in nulos.items():
        pct = (count / len(X)) * 100
        print(f"      - {var}: {count:,} ({pct:.1f}%)")
else:
    print("   No hay valores nulos en X")

nulos_y = y.isnull().sum()
if nulos_y > 0:
    print(f"\n   y tiene {nulos_y} valores nulos")
else:
    print(f"\n   y no tiene valores nulos")

# 8. GUARDAR X y y

print("\n8. GUARDANDO X y y...")

ruta_x = os.path.join(carpeta_modelo, "X_datos.csv")
ruta_y = os.path.join(carpeta_modelo, "y_datos.csv")

X.to_csv(ruta_x, index=False, encoding='utf-8-sig')
y.to_csv(ruta_y, index=False, encoding='utf-8-sig')

print(f"   X guardado en: {ruta_x}")
print(f"   y guardado en: {ruta_y}")

# 9. RESUMEN DEL PASO 1

print("\n" + "="*80)
print("RESUMEN DEL PASO 1")
print("="*80)

print(f"""
VARIABLE OBJETIVO (y):
   Nombre: pobre
   Definicion: 1 = Hogar en pobreza (ingreso per capita < ${LINEA_POBREZA:,.0f})
               0 = Hogar no pobre (ingreso per capita >= ${LINEA_POBREZA:,.0f})
   Distribucion: 
      - No pobres (0): {no_pobres:,} ({no_pobres/len(df)*100:.1f}%)
      - Pobres (1): {pobres:,} ({pobres/len(df)*100:.1f}%)

VARIABLES CARACTERISTICAS (X):
   Numero de variables: {X.shape[1]}
   Variables numericas: {len(vars_numericas)}
   Variables categoricas: {len(vars_categoricas)}
   Registros: {X.shape[0]:,}

ARCHIVOS GENERADOS:
   - {ruta_x}
   - {ruta_y}
""")

print("="*80)
print("PASO 1 COMPLETADO CON EXITO")
print("="*80)

print("\nVista previa de X (primeras 5 filas):")
print(X.head())

print("\nVista previa de y (primeros 10 valores):")
print(y.head(10).values)
