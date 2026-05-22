# Ajuste_umbral.py
# Ajuste del umbral de decision para optimizar Recall

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
carpeta_modelos = os.path.join(carpeta_modelo, "modelos_entrenados")
os.makedirs(carpeta_modelos, exist_ok=True)

print("="*80)
print("PASO 6: AJUSTE DEL UMBRAL DE DECISION")
print("="*80)

# ============================================
# 1. CARGAR DATOS Y MODELO
# ============================================
print("\n1. CARGANDO DATOS Y MODELO CAMPEON...")
X_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "X_train_preprocesado.csv"))
y_train = pd.read_csv(os.path.join(carpeta_modelo, "train", "y_train_preprocesado.csv")).squeeze()

with open(os.path.join(carpeta_modelos, "modelo_campeon.pkl"), 'rb') as f:
    modelo = pickle.load(f)

print(f"   X_train: {X_train.shape}")
print(f"   Modelo: GradientBoostingClassifier")

# ============================================
# 2. OBTENER PROBABILIDADES EN VALIDACION CRUZADA
# ============================================
print("\n2. OBTENIENDO PROBABILIDADES (Cross-Validation)...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_proba = cross_val_predict(modelo, X_train, y_train, cv=cv, method='predict_proba')[:, 1]

print(f"   Probabilidades obtenidas para {len(y_proba):,} registros")

# ============================================
# 3. EVALUAR DIFERENTES UMBRALES
# ============================================
print("\n3. EVALUANDO DIFERENTES UMBRALES...")

umbrales = np.arange(0.1, 0.9, 0.05)
resultados_umbrales = []

for umbral in umbrales:
    y_pred = (y_proba >= umbral).astype(int)
    
    recall = recall_score(y_train, y_pred)
    precision = precision_score(y_train, y_pred)
    f1 = f1_score(y_train, y_pred)
    
    resultados_umbrales.append({
        'umbral': umbral,
        'recall': recall,
        'precision': precision,
        'f1_score': f1
    })

df_umbrales = pd.DataFrame(resultados_umbrales)
print("\n   Resultados por umbral:")
print(df_umbrales.to_string(index=False))

# ============================================
# 4. SELECCIONAR UMBRAL OPTIMO
# ============================================
print("\n4. SELECCIONANDO UMBRAL OPTIMO...")

# Opcion 1: Maximizar F1-Score
mejor_f1 = df_umbrales.loc[df_umbrales['f1_score'].idxmax()]
print(f"\n   Opcion 1 - Maximo F1-Score:")
print(f"      Umbral: {mejor_f1['umbral']:.2f}")
print(f"      Recall: {mejor_f1['recall']:.4f} ({mejor_f1['recall']*100:.1f}%)")
print(f"      Precision: {mejor_f1['precision']:.4f} ({mejor_f1['precision']*100:.1f}%)")
print(f"      F1-Score: {mejor_f1['f1_score']:.4f}")

# Opcion 2: Recall objetivo (80%)
objetivo_recall = 0.80
umbrales_con_recall = df_umbrales[df_umbrales['recall'] >= objetivo_recall]
if len(umbrales_con_recall) > 0:
    mejor_recall = umbrales_con_recall.loc[umbrales_con_recall['precision'].idxmax()]
    print(f"\n   Opcion 2 - Recall >= {objetivo_recall*100:.0f}% (maximizar precision):")
    print(f"      Umbral: {mejor_recall['umbral']:.2f}")
    print(f"      Recall: {mejor_recall['recall']:.4f} ({mejor_recall['recall']*100:.1f}%)")
    print(f"      Precision: {mejor_recall['precision']:.4f} ({mejor_recall['precision']*100:.1f}%)")
    print(f"      F1-Score: {mejor_recall['f1_score']:.4f}")
else:
    mejor_recall = df_umbrales.loc[df_umbrales['recall'].idxmax()]
    print(f"\n   Opcion 2 - Maximo Recall alcanzable:")
    print(f"      Umbral: {mejor_recall['umbral']:.2f}")
    print(f"      Recall: {mejor_recall['recall']:.4f}")
    print(f"      Precision: {mejor_recall['precision']:.4f}")

# Opcion 3: Umbral por defecto (0.5) - buscar el mas cercano
umbral_default_row = df_umbrales.iloc[(df_umbrales['umbral'] - 0.5).abs().argsort()[:1]].iloc[0]
print(f"\n   Opcion 3 - Umbral por defecto (0.5):")
print(f"      Umbral: {umbral_default_row['umbral']:.2f}")
print(f"      Recall: {umbral_default_row['recall']:.4f} ({umbral_default_row['recall']*100:.1f}%)")
print(f"      Precision: {umbral_default_row['precision']:.4f} ({umbral_default_row['precision']*100:.1f}%)")
print(f"      F1-Score: {umbral_default_row['f1_score']:.4f}")

# Seleccionar umbral (para focalizar subsidios, priorizamos Recall)
umbral_seleccionado = mejor_recall['umbral']
print(f"\n   UMBRAL SELECCIONADO: {umbral_seleccionado:.2f}")
print(f"   (Priorizando Recall para no excluir hogares pobres)")

# ============================================
# 5. GUARDAR UMBRAL
# ============================================
print("\n5. GUARDANDO UMBRAL SELECCIONADO...")

with open(os.path.join(carpeta_modelos, "umbral_optimo.pkl"), 'wb') as f:
    pickle.dump(umbral_seleccionado, f)

print(f"   Umbral guardado en: {os.path.join(carpeta_modelos, 'umbral_optimo.pkl')}")

# ============================================
# 6. GRAFICO DE UMBRALES
# ============================================
print("\n6. GENERANDO GRAFICO DE UMBRALES...")

plt.figure(figsize=(12, 6))
plt.plot(df_umbrales['umbral'], df_umbrales['recall'], 'b-o', label='Recall', linewidth=2, markersize=8)
plt.plot(df_umbrales['umbral'], df_umbrales['precision'], 'r-s', label='Precision', linewidth=2, markersize=8)
plt.plot(df_umbrales['umbral'], df_umbrales['f1_score'], 'g-^', label='F1-Score', linewidth=2, markersize=8)
plt.axvline(x=umbral_seleccionado, color='purple', linestyle='--', linewidth=2, label=f'Umbral seleccionado ({umbral_seleccionado:.2f})')
plt.axhline(y=objetivo_recall, color='gray', linestyle=':', alpha=0.7, label=f'Recall objetivo ({objetivo_recall*100:.0f}%)')
plt.xlabel('Umbral de Decision', fontsize=12)
plt.ylabel('Metrica', fontsize=12)
plt.title('Ajuste de Umbral - Trade-off entre Recall y Precision', fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(carpeta_modelos, "ajuste_umbral.png"), dpi=300)
plt.close()
print(f"   Grafico guardado: {os.path.join(carpeta_modelos, 'ajuste_umbral.png')}")

# ============================================
# 7. MATRIZ DE CONFUSION CON UMBRAL SELECCIONADO
# ============================================
print("\n7. MATRIZ DE CONFUSION CON UMBRAL SELECCIONADO...")

y_pred_final = (y_proba >= umbral_seleccionado).astype(int)
cm = confusion_matrix(y_train, y_pred_final)

tn, fp, fn, tp = cm.ravel()

print(f"\n   Matriz de confusion:")
print(f"   ┌─────────────────┬────────────┬────────────┐")
print(f"   │                 │ Predicho 0 │ Predicho 1 │")
print(f"   ├─────────────────┼────────────┼────────────┤")
print(f"   │ Real 0 (No pobre)│   {tn:>8,} │   {fp:>8,} │")
print(f"   │ Real 1 (Pobre)   │   {fn:>8,} │   {tp:>8,} │")
print(f"   └─────────────────┴────────────┴────────────┘")

print(f"\n   Interpretacion:")
print(f"   - Verdaderos Negativos (correctamente no pobres): {tn:,}")
print(f"   - Falsos Positivos (erroneamente clasificados como pobres): {fp:,}")
print(f"   - Falsos Negativos (pobres no identificados): {fn:,}")
print(f"   - Verdaderos Positivos (pobres correctamente identificados): {tp:,}")

# ============================================
# 8. RESUMEN DEL PASO 6
# ============================================
print("\n" + "="*80)
print("RESUMEN DEL PASO 6")
print("="*80)

print(f"""
AJUSTE DE UMBRAL COMPLETADO:

METRICA PRIORIZADA: Recall (identificar hogares pobres para subsidios)
UMBRAL SELECCIONADO: {umbral_seleccionado:.2f}

RENDIMIENTO CON UMBRAL SELECCIONADO:
   - Recall: {mejor_recall['recall']:.4f} ({mejor_recall['recall']*100:.1f}% de pobres identificados)
   - Precision: {mejor_recall['precision']:.4f} ({mejor_recall['precision']*100:.1f}% de predicciones correctas)
   - F1-Score: {mejor_recall['f1_score']:.4f}

COMPARATIVA CON UMBRAL DEFAULT (0.5):
   - Recall: {umbral_default_row['recall']:.4f} vs {mejor_recall['recall']:.4f} 
     (mejora de {(mejor_recall['recall']-umbral_default_row['recall'])*100:.1f} puntos porcentuales)
   - Precision: {umbral_default_row['precision']:.4f} vs {mejor_recall['precision']:.4f}
     (sacrificio de {(umbral_default_row['precision']-mejor_recall['precision'])*100:.1f} puntos porcentuales)

MATRIZ DE CONFUSION (Validacion Cruzada):
   - Total pobres reales: {tp+fn:,}
   - Pobres identificados correctamente: {tp:,} ({tp/(tp+fn)*100:.1f}%)
   - Pobres no identificados: {fn:,} ({fn/(tp+fn)*100:.1f}%)

ARCHIVOS GENERADOS:
   - {os.path.join(carpeta_modelos, 'umbral_optimo.pkl')}
   - {os.path.join(carpeta_modelos, 'ajuste_umbral.png')}
""")

print("="*80)
print("PASO 6 COMPLETADO CON EXITO")
print("="*80)