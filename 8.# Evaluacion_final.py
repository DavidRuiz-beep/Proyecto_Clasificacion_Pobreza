# Evaluacion_final.py
# Evaluacion final del modelo con datos de prueba

import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, confusion_matrix, classification_report)
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Configuracion
ruta_base = r"C:\Users\kfeli\Documents\Universidad Externado\8vo SEMESTRE\Inteligencia artificial\Proyecto\GEIH_2023"
carpeta_modelo = os.path.join(ruta_base, "modelo_pobreza")
carpeta_modelos = os.path.join(carpeta_modelo, "modelos_entrenados")
carpeta_evaluacion = os.path.join(carpeta_modelo, "evaluacion_final")
os.makedirs(carpeta_evaluacion, exist_ok=True)

print("="*80)
print("PASO 7: EVALUACION FINAL CON DATOS DE PRUEBA")
print("="*80)

# ============================================
# 1. CARGAR DATOS DE PRUEBA Y MODELO
# ============================================
print("\n1. CARGANDO DATOS DE PRUEBA Y MODELO...")

X_test = pd.read_csv(os.path.join(carpeta_modelo, "test", "X_test_preprocesado.csv"))
y_test = pd.read_csv(os.path.join(carpeta_modelo, "test", "y_test_preprocesado.csv")).squeeze()

with open(os.path.join(carpeta_modelos, "modelo_campeon.pkl"), 'rb') as f:
    modelo = pickle.load(f)

with open(os.path.join(carpeta_modelos, "umbral_optimo.pkl"), 'rb') as f:
    umbral_optimo = pickle.load(f)

print(f"   X_test: {X_test.shape}")
print(f"   y_test: {y_test.shape}")
print(f"   Modelo: GradientBoostingClassifier")
print(f"   Umbral optimo: {umbral_optimo:.2f}")

# Distribucion de prueba
print(f"\n   Distribucion real en prueba:")
print(f"      No pobre (0): {(y_test == 0).sum():,} ({(y_test == 0).mean()*100:.1f}%)")
print(f"      Pobre (1): {(y_test == 1).sum():,} ({(y_test == 1).mean()*100:.1f}%)")

# ============================================
# 2. REALIZAR PREDICCIONES
# ============================================
print("\n2. REALIZANDO PREDICCIONES...")

# Probabilidades
y_proba = modelo.predict_proba(X_test)[:, 1]

# Predicciones con umbral optimo
y_pred = (y_proba >= umbral_optimo).astype(int)

print(f"   Predicciones completadas para {len(y_pred):,} hogares")

# ============================================
# 3. CALCULAR METRICAS
# ============================================
print("\n3. CALCULANDO METRICAS DE DESEMPEÑO...")

# Metricas basicas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\n   METRICAS FINALES DEL MODELO:")
print(f"   ═══════════════════════════════════════")
print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"   Precision: {precision:.4f} ({precision*100:.1f}%)")
print(f"   Recall:    {recall:.4f} ({recall*100:.1f}%)")
print(f"   F1-Score:  {f1:.4f}")
print(f"   ROC-AUC:   {roc_auc:.4f}")

# ============================================
# 4. MATRIZ DE CONFUSION
# ============================================
print("\n4. MATRIZ DE CONFUSION...")

cm = confusion_matrix(y_test, y_pred)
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
# 5. REPORTE DE CLASIFICACION
# ============================================
print("\n5. REPORTE DE CLASIFICACION DETALLADO...")

print("\n   Classification Report:")
print("   " + "="*50)
print(classification_report(y_test, y_pred, target_names=['No Pobre', 'Pobre']))

# ============================================
# 6. GRAFICOS DE EVALUACION
# ============================================
print("\n6. GENERANDO GRAFICOS DE EVALUACION...")

# Grafico 1: Matriz de confusion
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Pobre', 'Pobre'],
            yticklabels=['No Pobre', 'Pobre'])
plt.title('Matriz de Confusion - Evaluacion Final', fontsize=14, fontweight='bold')
plt.ylabel('Real')
plt.xlabel('Predicho')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_evaluacion, "matriz_confusion.png"), dpi=300)
plt.close()
print(f"   Grafico guardado: matriz_confusion.png")

# Grafico 2: Curva ROC
from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC-AUC = {roc_auc:.4f}')
plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Clasificador Aleatorio')
plt.scatter(fpr[thresholds >= umbral_optimo][0], tpr[thresholds >= umbral_optimo][0], 
            color='green', s=100, zorder=5, label=f'Umbral = {umbral_optimo:.2f}')
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)', fontsize=12)
plt.ylabel('Tasa de Verdaderos Positivos (Recall)', fontsize=12)
plt.title('Curva ROC - Evaluacion Final', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(carpeta_evaluacion, "curva_roc.png"), dpi=300)
plt.close()
print(f"   Grafico guardado: curva_roc.png")

# Grafico 3: Distribucion de probabilidades
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(y_proba[y_test == 0], bins=50, alpha=0.5, color='green', label='No Pobres', density=True)
plt.hist(y_proba[y_test == 1], bins=50, alpha=0.5, color='red', label='Pobres', density=True)
plt.axvline(x=umbral_optimo, color='purple', linestyle='--', linewidth=2, label=f'Umbral ({umbral_optimo:.2f})')
plt.xlabel('Probabilidad de ser Pobre')
plt.ylabel('Densidad')
plt.title('Distribucion de Probabilidades por Clase')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
metricas = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
valores = [accuracy, precision, recall, f1]
colores = ['steelblue', 'coral', 'seagreen', 'purple']
plt.bar(metricas, valores, color=colores, edgecolor='black')
plt.ylim(0, 1)
plt.ylabel('Valor')
plt.title('Metricas de Desempeño del Modelo')
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(valores):
    plt.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(carpeta_evaluacion, "metricas_finales.png"), dpi=300)
plt.close()
print(f"   Grafico guardado: metricas_finales.png")

# ============================================
# 7. GUARDAR RESULTADOS
# ============================================
print("\n7. GUARDANDO RESULTADOS DE EVALUACION...")

resultados = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1,
    'roc_auc': roc_auc,
    'umbral_optimo': umbral_optimo,
    'matriz_confusion': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
}

with open(os.path.join(carpeta_evaluacion, "resultados_evaluacion.pkl"), 'wb') as f:
    pickle.dump(resultados, f)

# Guardar CSV con metricas
df_metricas = pd.DataFrame([{
    'metricas': 'accuracy', 'train': None, 'test': accuracy
}])
df_metricas.to_csv(os.path.join(carpeta_evaluacion, "metricas_test.csv"), index=False)

print(f"   Resultados guardados en: {carpeta_evaluacion}")

# ============================================
# 8. RESUMEN FINAL
# ============================================
print("\n" + "="*80)
print("RESUMEN FINAL DEL MODELO - PASO 7")
print("="*80)

print(f"""
EVALUACION FINAL COMPLETADA:

DATOS DE PRUEBA:
   - Total hogares: {len(y_test):,}
   - Hogares no pobres: {(y_test == 0).sum():,} ({(y_test == 0).mean()*100:.1f}%)
   - Hogares pobres: {(y_test == 1).sum():,} ({(y_test == 1).mean()*100:.1f}%)

RENDIMIENTO DEL MODELO (Gradient Boosting con umbral {umbral_optimo:.2f}):

   ┌─────────────────────────────────────────────────────────┐
   │  METRICA       │  VALOR   │  INTERPRETACION              │
   ├─────────────────────────────────────────────────────────┤
   │  Accuracy      │  {accuracy:.4f}  │  {accuracy*100:.1f}% de aciertos totales      │
   │  Precision     │  {precision:.4f}  │  {precision*100:.1f}% de predicciones correctas │
   │  Recall        │  {recall:.4f}  │  {recall*100:.1f}% de pobres identificados    │
   │  F1-Score      │  {f1:.4f}  │  Balance entre precision y recall │
   │  ROC-AUC       │  {roc_auc:.4f}  │  {roc_auc*100:.1f}% poder de discriminacion  │
   └─────────────────────────────────────────────────────────┘

IMPACTO PARA FOCALIZACION DE SUBSIDIOS:
   - De {tp+fn:,} hogares pobres reales, el modelo identifica {tp:,} ({recall*100:.1f}%)
   - Se evitarian entregar subsidios a {fp:,} hogares no pobres (errores tipo I)
   - Quedarian sin subsidio {fn:,} hogares pobres (errores tipo II)

ARCHIVOS GENERADOS:
   - {os.path.join(carpeta_evaluacion, 'matriz_confusion.png')}
   - {os.path.join(carpeta_evaluacion, 'curva_roc.png')}
   - {os.path.join(carpeta_evaluacion, 'metricas_finales.png')}
   - {os.path.join(carpeta_evaluacion, 'resultados_evaluacion.pkl')}
""")

print("="*80)
print("PASO 7 COMPLETADO CON EXITO")
print("="*80)
print("\n🎯 MODELO DE CLASIFICACION PARA POBREZA - DESARROLLADO COMPLETAMENTE")