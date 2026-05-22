# EDA_ENTRENAMIENTO.py
# EDA exclusivamente sobre datos de entrenamiento

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
carpeta_eda = os.path.join(carpeta_modelo, "eda_train")
os.makedirs(carpeta_eda, exist_ok=True)

# Configuracion de graficos
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

print("="*80)
print("PASO 3: EDA - SOLO SOBRE DATOS DE ENTRENAMIENTO")
print("="*80)

# ============================================
# 1. CARGAR DATOS DE ENTRENAMIENTO
# ============================================
print("\n1. CARGANDO DATOS DE ENTRENAMIENTO...")
X_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "X_train.csv"))
y_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "y_train.csv")).squeeze()

print(f"   X_train: {X_train.shape}")
print(f"   y_train: {y_train.shape}")

# Combinar X y y para analisis
df_train = X_train.copy()
df_train['pobre'] = y_train.values

print(f"   Total registros entrenamiento: {len(df_train):,}")

# ============================================
# 2. ANALISIS DE VARIABLE OBJETIVO
# ============================================
print("\n2. ANALISIS DE VARIABLE OBJETIVO (pobre)...")

pobres = df_train['pobre'].sum()
no_pobres = len(df_train) - pobres

print(f"   Distribucion en entrenamiento:")
print(f"      No pobre (0): {no_pobres:,} ({no_pobres/len(df_train)*100:.1f}%)")
print(f"      Pobre (1): {pobres:,} ({pobres/len(df_train)*100:.1f}%)")

# Grafico de distribucion
plt.figure(figsize=(6, 5))
df_train['pobre'].value_counts().plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.xlabel('Clase')
plt.ylabel('Numero de Hogares')
plt.title('Distribucion de Hogares Pobres vs No Pobres (Entrenamiento)', fontsize=12, fontweight='bold')
plt.xticks([0, 1], ['No Pobre', 'Pobre'], rotation=0)
plt.grid(True, alpha=0.3, axis='y')

for i, v in enumerate([no_pobres, pobres]):
    plt.text(i, v + 500, f'{v:,}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(carpeta_eda, "distribucion_pobreza.png"), dpi=300)
plt.close()
print("   Grafico guardado: distribucion_pobreza.png")

# ============================================
# 3. ANALISIS DE VARIABLES NUMERICAS
# ============================================
print("\n3. ANALISIS DE VARIABLES NUMERICAS...")

vars_numericas = ['num_personas', 'acceso_servicios', 'num_ocupados', 'num_desocupados', 'hogar_con_desempleo']

print("\n   Estadisticas por clase:")
for var in vars_numericas:
    print(f"\n   {var}:")
    print(f"      Pobres (1) - media: {df_train[df_train['pobre']==1][var].mean():.2f}, std: {df_train[df_train['pobre']==1][var].std():.2f}")
    print(f"      No pobres (0) - media: {df_train[df_train['pobre']==0][var].mean():.2f}, std: {df_train[df_train['pobre']==0][var].std():.2f}")

# Grafico de distribucion de variables numericas (histogramas)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, var in enumerate(vars_numericas):
    # Histograma por clase
    for clase, color, label in [(0, 'green', 'No Pobre'), (1, 'red', 'Pobre')]:
        axes[i].hist(df_train[df_train['pobre'] == clase][var], bins=30, alpha=0.5, color=color, label=label, density=True)
    axes[i].set_xlabel(var)
    axes[i].set_ylabel('Densidad')
    axes[i].set_title(f'Distribucion de {var}')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

# Eliminar subplot extra si hay mas de 5 variables
for j in range(len(vars_numericas), 6):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig(os.path.join(carpeta_eda, "variables_numericas_hist.png"), dpi=300)
plt.close()
print("   Grafico guardado: variables_numericas_hist.png")

# Boxplots por separado
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, var in enumerate(vars_numericas):
    data_to_plot = [df_train[df_train['pobre'] == 0][var].dropna(),
                    df_train[df_train['pobre'] == 1][var].dropna()]
    bp = axes[i].boxplot(data_to_plot, labels=['No Pobre', 'Pobre'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')
    axes[i].set_ylabel(var)
    axes[i].set_title(f'Boxplot de {var}')
    axes[i].grid(True, alpha=0.3)

# Eliminar subplot extra
for j in range(len(vars_numericas), 6):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig(os.path.join(carpeta_eda, "variables_numericas_boxplot.png"), dpi=300)
plt.close()
print("   Grafico guardado: variables_numericas_boxplot.png")

# ============================================
# 4. ANALISIS DE VARIABLES CATEGORICAS
# ============================================
print("\n4. ANALISIS DE VARIABLES CATEGORICAS...")

vars_categoricas = ['nivel_educativo', 'material_pisos', 'material_paredes']

for var in vars_categoricas:
    print(f"\n   {var}:")
    # Distribucion por clase
    cross_tab = pd.crosstab(df_train[var], df_train['pobre'], normalize='index') * 100
    print(f"      Top 5 categorias por proporcion de pobres:")
    print(cross_tab.sort_values(1, ascending=False).head(5))

# Grafico de variables categoricas
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for i, var in enumerate(vars_categoricas):
    # Proporcion de pobres por categoria
    prop_pobres = df_train.groupby(var)['pobre'].mean() * 100
    prop_pobres = prop_pobres.sort_values(ascending=False).head(10)
    
    axes[i].barh(range(len(prop_pobres)), prop_pobres.values, color='coral', edgecolor='black')
    axes[i].set_yticks(range(len(prop_pobres)))
    axes[i].set_yticklabels(prop_pobres.index, fontsize=8)
    axes[i].set_xlabel('Proporcion de Pobres (%)')
    axes[i].set_title(f'Proporcion de Pobres por {var}')
    axes[i].grid(True, alpha=0.3, axis='x')
    
    for j, v in enumerate(prop_pobres.values):
        axes[i].text(v + 1, j, f'{v:.1f}%', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(carpeta_eda, "variables_categoricas.png"), dpi=300)
plt.close()
print("   Grafico guardado: variables_categoricas.png")

# ============================================
# 5. MATRIZ DE CORRELACION
# ============================================
print("\n5. MATRIZ DE CORRELACION...")

# Correlacion entre variables numericas y pobreza
correlaciones = df_train[vars_numericas + ['pobre']].corr()
corr_con_pobre = correlaciones['pobre'].sort_values(ascending=False)

print("\n   Correlacion con variable objetivo (pobre):")
for var, corr in corr_con_pobre.items():
    if var != 'pobre':
        print(f"      {var}: {corr:.4f}")

plt.figure(figsize=(10, 8))
sns.heatmap(correlaciones, annot=True, cmap='coolwarm', center=0, fmt='.3f', square=True)
plt.title('Matriz de Correlacion - Datos de Entrenamiento', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_eda, "matriz_correlacion.png"), dpi=300)
plt.close()
print("   Grafico guardado: matriz_correlacion.png")

# ============================================
# 6. ANALISIS DE VALORES NULOS
# ============================================
print("\n6. ANALISIS DE VALORES NULOS...")

nulos = df_train.isnull().sum()
nulos = nulos[nulos > 0]

if len(nulos) > 0:
    print("\n   Variables con valores nulos:")
    for var, count in nulos.items():
        pct = (count / len(df_train)) * 100
        print(f"      - {var}: {count:,} ({pct:.1f}%)")
else:
    print("   No hay valores nulos en los datos de entrenamiento")

# ============================================
# 7. RESUMEN DEL PASO 3
# ============================================
print("\n" + "="*80)
print("RESUMEN DEL PASO 3")
print("="*80)

print(f"""
EDA REALIZADO SOBRE DATOS DE ENTRENAMIENTO:

TOTAL REGISTROS ANALIZADOS: {len(df_train):,}

VARIABLES ANALIZADAS:
   - Numericas ({len(vars_numericas)}): {vars_numericas}
   - Categoricas ({len(vars_categoricas)}): {vars_categoricas}

CORRELACIONES DESTACADAS CON POBREZA:
""")

for var, corr in corr_con_pobre.items():
    if var != 'pobre':
        print(f"   - {var}: {corr:.4f}")

print(f"""

PRINCIPALES HALLAZGOS:
   1. Los hogares pobres tienen en promedio {df_train[df_train['pobre']==1]['num_personas'].mean() - df_train[df_train['pobre']==0]['num_personas'].mean():.1f} personas mas que los no pobres
   2. Los hogares pobres tienen {df_train[df_train['pobre']==1]['acceso_servicios'].mean() - df_train[df_train['pobre']==0]['acceso_servicios'].mean():.2f} puntos menos en acceso a servicios
   3. Los hogares pobres tienen {df_train[df_train['pobre']==1]['hogar_con_desempleo'].mean() - df_train[df_train['pobre']==0]['hogar_con_desempleo'].mean():.2f} puntos mas de probabilidad de tener desempleo
   4. {'Hay' if len(nulos) > 0 else 'No hay'} valores nulos en los datos de entrenamiento

ARCHIVOS GENERADOS:
   - {os.path.join(carpeta_eda, 'distribucion_pobreza.png')}
   - {os.path.join(carpeta_eda, 'variables_numericas_hist.png')}
   - {os.path.join(carpeta_eda, 'variables_numericas_boxplot.png')}
   - {os.path.join(carpeta_eda, 'variables_categoricas.png')}
   - {os.path.join(carpeta_eda, 'matriz_correlacion.png')}
""")

print("="*80)
print("PASO 3 COMPLETADO CON EXITO")
print("="*80)

print("\nResumen estadistico por clase:")
print(df_train.groupby('pobre')[vars_numericas].mean().round(2))