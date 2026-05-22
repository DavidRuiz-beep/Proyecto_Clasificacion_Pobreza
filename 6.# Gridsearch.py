# Gridsearch.py
# GridSearchCV para optimizar hiperparametros de multiples modelos

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, make_scorer
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
carpeta_modelos = os.path.join(carpeta_modelo, "modelos_entrenados")
os.makedirs(carpeta_modelos, exist_ok=True)

print("="*80)
print("PASO 5: GRIDSEARCHCV - OPTIMIZACION DE HIPERPARAMETROS")
print("="*80)

# ============================================
# 1. CARGAR DATOS PREPROCESADOS
# ============================================
print("\n1. CARGANDO DATOS PREPROCESADOS...")
X_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "X_train_preprocesado.csv"))
y_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "y_train_preprocesado.csv")).squeeze()

print(f"   X_train: {X_train.shape}")
print(f"   y_train: {y_train.shape}")
print(f"   Distribucion: 0={sum(y_train==0)}, 1={sum(y_train==1)}")

# ============================================
# 2. CONFIGURAR VALIDACION CRUZADA
# ============================================
print("\n2. CONFIGURANDO VALIDACION CRUZADA...")

# Validacion cruzada estratificada de 5 folds
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"   StratifiedKFold: 5 folds")
print(f"   Metrica a optimizar: ROC-AUC")

# ============================================
# 3. DEFINIR MODELOS Y HIPERPARAMETROS
# ============================================
print("\n3. DEFINICIÓN DE MODELOS Y HIPERPARAMETROS...")

modelos = {
    'Regresion_Logistica': {
        'modelo': LogisticRegression(random_state=42, max_iter=1000),
        'params': {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }
    },
    'KNN': {
        'modelo': KNeighborsClassifier(),
        'params': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance']
        }
    },
    'Arbol_Decision': {
        'modelo': DecisionTreeClassifier(random_state=42),
        'params': {
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    },
    'Random_Forest': {
        'modelo': RandomForestClassifier(random_state=42, n_jobs=-1),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    },
    'Gradient_Boosting': {
        'modelo': GradientBoostingClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5]
        }
    }
}

print(f"   Modelos a evaluar: {list(modelos.keys())}")

# ============================================
# 4. EJECUTAR GRIDSEARCH PARA CADA MODELO
# ============================================
print("\n4. EJECUTANDO GRIDSEARCHCV...")
print("-" * 60)

resultados = []
mejor_modelo_global = None
mejor_score_global = 0
mejor_nombre_global = ""

for nombre, config in modelos.items():
    print(f"\n   Entrenando: {nombre}...")
    print(f"      Combinaciones de hiperparametros: {np.prod([len(v) for v in config['params'].values()])}")
    
    # Crear GridSearchCV
    grid_search = GridSearchCV(
        estimator=config['modelo'],
        param_grid=config['params'],
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )
    
    # Entrenar
    grid_search.fit(X_train, y_train)
    
    # Guardar resultados
    resultados.append({
        'modelo': nombre,
        'mejor_score': grid_search.best_score_,
        'mejor_params': grid_search.best_params_,
        'mejor_estimador': grid_search.best_estimator_
    })
    
    print(f"      Mejor ROC-AUC: {grid_search.best_score_:.4f}")
    print(f"      Mejores parametros: {grid_search.best_params_}")
    
    # Guardar mejor modelo global
    if grid_search.best_score_ > mejor_score_global:
        mejor_score_global = grid_search.best_score_
        mejor_nombre_global = nombre
        mejor_modelo_global = grid_search.best_estimator_

# ============================================
# 5. RESULTADOS COMPARATIVOS
# ============================================
print("\n" + "="*80)
print("5. RESULTADOS COMPARATIVOS")
print("="*80)

# Crear dataframe de resultados
df_resultados = pd.DataFrame([
    {'Modelo': r['modelo'], 'ROC-AUC_Validacion': r['mejor_score']}
    for r in resultados
]).sort_values('ROC-AUC_Validacion', ascending=False)

print("\n   Ranking de modelos:")
print(df_resultados.to_string(index=False))

print(f"\n   MODELO CAMPEON: {mejor_nombre_global}")
print(f"   ROC-AUC en validacion: {mejor_score_global:.4f}")

# ============================================
# 6. GUARDAR MODELO CAMPEON
# ============================================
print("\n6. GUARDANDO MODELO CAMPEON...")

ruta_modelo = os.path.join(carpeta_modelos, "modelo_campeon.pkl")
with open(ruta_modelo, 'wb') as f:
    pickle.dump(mejor_modelo_global, f)

print(f"   Modelo guardado en: {ruta_modelo}")

# Guardar resultados completos
df_resultados.to_csv(os.path.join(carpeta_modelos, "resultados_gridsearch.csv"), index=False)
print(f"   Resultados guardados en: {os.path.join(carpeta_modelos, 'resultados_gridsearch.csv')}")

# ============================================
# 7. RESUMEN DEL PASO 5
# ============================================
print("\n" + "="*80)
print("RESUMEN DEL PASO 5")
print("="*80)

print(f"""
GRIDSEARCH COMPLETADO:

MODELOS EVALUADOS: {len(modelos)}
VALIDACION CRUZADA: 5 folds estratificados
METRICA: ROC-AUC

RANKING FINAL:
""")

for i, row in df_resultados.iterrows():
    print(f"   {i+1}. {row['Modelo']}: {row['ROC-AUC_Validacion']:.4f}")

print(f"""
MODELO CAMPEON:
   Nombre: {mejor_nombre_global}
   ROC-AUC Validacion: {mejor_score_global:.4f}

ARCHIVOS GENERADOS:
   - {ruta_modelo}
   - {os.path.join(carpeta_modelos, 'resultados_gridsearch.csv')}
""")

print("="*80)
print("PASO 5 COMPLETADO CON EXITO")
print("="*80)