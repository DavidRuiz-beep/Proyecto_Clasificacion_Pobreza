# Union_BASE_FINAL_GEIH.py
# Script para unir las bases limpias de 2023, 2024 y 2025

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion

ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"

# Definir rutas de cada año - NOMBRES CORRECTOS

rutas = {
    2023: os.path.join(ruta_base, "2023", "GEIH_2023_limpia_hogares.csv"),
    2024: os.path.join(ruta_base, "2024", "GEIH_2024_hogares_limpia.csv"),
    2025: os.path.join(ruta_base, "2025", "GEIH_2025_hogares_limpia.csv")
}

print("="*80)
print("UNION DE BASES LIMPIAS GEIH - 2023, 2024, 2025")
print("="*80)

# 1. CARGAR CADA BASE

print("\n1. CARGANDO BASES POR AÑO...")
print("-" * 50)

bases = {}

for año, ruta in rutas.items():
    if os.path.exists(ruta):
        df = pd.read_csv(ruta)
        df['ANIO'] = año
        bases[año] = df
        print(f"   {año}: {len(df):,} hogares, {len(df.columns)} variables")
        print(f"      Ruta: {ruta}")
    else:
        print(f"   {año}: Archivo no encontrado en {ruta}")

# 2. VERIFICAR QUE TENEMOS LOS TRES AÑOS

print("\n2. VERIFICANDO AÑOS CARGADOS...")
print("-" * 50)

for año in [2023, 2024, 2025]:
    if año in bases:
        print(f"   {año}: OK - {len(bases[año]):,} hogares")
    else:
        print(f"   {año}: FALTA - No se encontro el archivo")

if len(bases) < 3:
    print("\n   ADVERTENCIA: No se encontraron los tres años")
    print("   Se procedera con los años disponibles")

# 3. VERIFICAR COLUMNAS COMUNES

print("\n3. VERIFICANDO COLUMNAS COMUNES...")
print("-" * 50)

# Obtener columnas de cada base

columnas_por_año = {}
for año, df in bases.items():
    columnas_por_año[año] = set(df.columns)
    print(f"   {año}: {len(df.columns)} columnas")

# Encontrar columnas comunes a todos los años presentes

columnas_comunes = set.intersection(*columnas_por_año.values())
print(f"\n   Columnas comunes en todos los años: {len(columnas_comunes)}")
print(f"   {sorted(list(columnas_comunes))[:15]}...")

# Mostrar columnas que no son comunes

for año, cols in columnas_por_año.items():
    exclusivas = cols - columnas_comunes
    if exclusivas:
        print(f"\n   {año} tiene columnas exclusivas ({len(exclusivas)}):")
        for col in list(exclusivas)[:5]:
            print(f"      - {col}")

# 4. UNIFICAR BASES

print("\n4. UNIFICANDO BASES...")
print("-" * 50)

# Usar solo columnas comunes

columnas_usar = list(columnas_comunes)

# Crear lista de dataframes con las mismas columnas

dfs_para_unir = []

for año, df in bases.items():
    # Seleccionar solo columnas comunes
    df_filtrado = df[columnas_usar].copy()
    dfs_para_unir.append(df_filtrado)
    print(f"   {año}: {len(df_filtrado):,} hogares, {len(df_filtrado.columns)} columnas")

# Unir todos los dataframes

base_unificada = pd.concat(dfs_para_unir, ignore_index=True)

print(f"\n   Base unificada: {len(base_unificada):,} hogares")
print(f"   Total de columnas: {len(base_unificada.columns)}")
print(f"\n   Distribucion por año:")
for año in sorted(bases.keys()):
    count = (base_unificada['ANIO'] == año).sum()
    print(f"      {año}: {count:,} hogares ({count/len(base_unificada)*100:.1f}%)")

# 5. ESTADISTICAS POR AÑO

print("\n5. ESTADISTICAS POR AÑO...")
print("-" * 50)

comparativa = []

for año in sorted(bases.keys()):
    df_año = base_unificada[base_unificada['ANIO'] == año]
    
    fila = {'Año': año}
    
    # Demografia
    fila['Total_Hogares'] = len(df_año)
    if 'num_personas' in df_año.columns:
        fila['Total_Personas'] = df_año['num_personas'].sum()
        fila['Prom_Personas'] = round(df_año['num_personas'].mean(), 2)
        fila['Hogares_Unipersonales'] = (df_año['num_personas'] == 1).sum()
        fila['Pct_Unipersonales'] = round((df_año['num_personas'] == 1).mean() * 100, 1)
    
    # Ingresos
    if 'ingreso_per_capita' in df_año.columns:
        ingreso_positivo = df_año[df_año['ingreso_per_capita'] > 0]['ingreso_per_capita']
        if len(ingreso_positivo) > 0:
            fila['Ingreso_Promedio'] = round(ingreso_positivo.mean(), 0)
            fila['Ingreso_Mediano'] = round(ingreso_positivo.median(), 0)
        fila['Hogares_Sin_Ingreso'] = len(df_año) - len(ingreso_positivo)
        fila['Pct_Sin_Ingreso'] = round(((len(df_año) - len(ingreso_positivo)) / len(df_año)) * 100, 1)
    
    # Servicios
    if 'acceso_servicios' in df_año.columns:
        fila['Indice_Servicios'] = round(df_año['acceso_servicios'].mean(), 2)
        fila['Acceso_Total'] = (df_año['acceso_servicios'] == 5).sum()
        fila['Pct_Acceso_Total'] = round((df_año['acceso_servicios'] == 5).mean() * 100, 1)
    
    # Vivienda
    if 'material_pisos' in df_año.columns:
        fila['Piso_Tierra'] = (df_año['material_pisos'] == 'Tierra').sum()
        fila['Pct_Piso_Tierra'] = round((df_año['material_pisos'] == 'Tierra').mean() * 100, 1)
    
    # Empleo
    if 'hogar_con_desempleo' in df_año.columns:
        fila['Hogares_Desempleo'] = df_año['hogar_con_desempleo'].sum()
        fila['Pct_Desempleo'] = round(df_año['hogar_con_desempleo'].mean() * 100, 1)
        if 'num_ocupados' in df_año.columns:
            fila['Prom_Ocupados'] = round(df_año['num_ocupados'].mean(), 2)
    
    # Educacion
    if 'nivel_educativo' in df_año.columns:
        educacion_superior = df_año['nivel_educativo'].isin(['Superior universitaria', 'Posgrado', 'Superior no universitaria']).sum()
        fila['Pct_Educacion_Superior'] = round((educacion_superior / len(df_año)) * 100, 1)
        fila['Nivel_Comun'] = df_año['nivel_educativo'].mode().iloc[0] if not df_año['nivel_educativo'].mode().empty else 'N/A'
    
    comparativa.append(fila)

df_comparativa = pd.DataFrame(comparativa)
print("\n📊 COMPARATIVA POR AÑO:")
print(df_comparativa.to_string(index=False))

# 6. GUARDAR BASE UNIFICADA

print("\n6. GUARDANDO BASE UNIFICADA...")
print("-" * 50)

ruta_salida = os.path.join(ruta_base, "GEIH_2023_2024_2025_unificada.csv")
base_unificada.to_csv(ruta_salida, index=False, encoding='utf-8-sig')
print(f"   Base guardada en: {ruta_salida}")

ruta_comparativa = os.path.join(ruta_base, "comparativa_anual_2023_2025_completa.csv")
df_comparativa.to_csv(ruta_comparativa, index=False, encoding='utf-8-sig')
print(f"   Comparativa guardada en: {ruta_comparativa}")

# 7. REPORTE FINAL CON LOS TRES AÑOS

print("\n" + "="*80)
print("REPORTE FINAL - GEIH 2023, 2024, 2025")
print("="*80)

print("\n" + "="*80)
print("PROCESO COMPLETADO CON EXITO")
print("="*80)
print(f"\nArchivos generados:")
print(f"   1. {ruta_salida}")
print(f"   2. {ruta_comparativa}")
print(f"\nTotal de registros unificados: {len(base_unificada):,}")
print(f"Años incluidos: {sorted(bases.keys())}")