# Clasificación de Hogares en Condición de Pobreza mediante Modelos de Machine Learning

## Un enfoque para la focalización de subsidios sociales en Colombia

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style](https://img.shields.io/badge/Code%20style-PEP8-black.svg)](https://www.python.org/dev/peps/pep-0008/)


##  Descripción del Proyecto

Este proyecto desarrolla un modelo de **clasificación supervisada** para identificar hogares en condición de pobreza utilizando datos de la **Gran Encuesta Integrada de Hogares (GEIH)** del DANE para el periodo 2023-2025.

El objetivo principal es mejorar la focalización de subsidios sociales en Colombia, reduciendo tanto la exclusión de hogares pobres (falsos negativos) como la fuga de recursos hacia hogares no pobres (falsos positivos).

### Resultados Clave

| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **Recall** | **83.8%** | 84 de cada 100 hogares pobres son identificados |
| **Precision** | 60.1% | 6 de cada 10 seleccionados son realmente pobres |
| **ROC-AUC** | 85.9% | Excelente poder de discriminación |
| **Modelo campeón** | Gradient Boosting | Mejor desempeño entre 5 modelos evaluados |


## Estructura del Repositorio
GEIH_2023/
│
├──  2023/ # Datos y scripts del año 2023
│ ├── GEIH_2023_limpia_hogares.csv # Base limpia de hogares 2023
│ └── EDA_resultados/ # Gráficos del EDA 2023
│
├──  2024/ # Datos y scripts del año 2024
│ ├── GEIH_2024_hogares_limpia.csv # Base limpia de hogares 2024
│ └── EDA_resultados_2024/ # Gráficos del EDA 2024
│
├──  2025/ # Datos y scripts del año 2025
│ ├── GEIH_2025_hogares_limpia.csv # Base limpia de hogares 2025
│ └── EDA_resultados_2025/ # Gráficos del EDA 2025
│
├──  modelo_pobreza/ # Modelo de clasificación de pobreza
│ ├──  train/ # Datos de entrenamiento
│ ├──  test/ # Datos de prueba
│ ├──  preprocesamiento/ # Parámetros de preprocesamiento
│ ├──  modelos_entrenados/ # Modelos guardados (.pkl)
│ ├──  eda_train/ # Gráficos del EDA (entrenamiento)
│ └──  evaluacion_final/ # Resultados finales y gráficos
│
├── GEIH_2023_2024_2025_unificada.csv # Base unificada 2023-2025
├── comparativa_anual_2023_2025_completa.csv # Comparativa por año
│
├── Proyecto.py # Script principal de procesamiento
├── requirements.txt # Dependencias del proyecto
├── README.md # Este archivo
└── LICENSE # Licencia del proyecto


##  Fuente de Datos

**Gran Encuesta Integrada de Hogares (GEIH) - DANE**

| Característica | Descripción |
|----------------|-------------|
| **Periodo** | 2023, 2024, 2025 |
| **Total hogares** | 778,850 |
| **Hogares con ingreso válido** | 378,149 |
| **Variables** | 23 en base final, 8 predictoras |
| **Variable objetivo** | pobre (ingreso per cápita < $435,000 COP) |

### Variables Utilizadas

| Tipo | Variables |
|------|-----------|
| **Numéricas** | `num_personas`, `acceso_servicios`, `num_ocupados`, `num_desocupados`, `hogar_con_desempleo` |
| **Categóricas** | `nivel_educativo`, `material_pisos`, `material_paredes` |


##  Instalación y Requisitos

### Requisitos Previos

- Python 3.11 o superior
- pip (gestor de paquetes de Python)

### Instalación

# Clonar el repositorio
git clone https://github.com/TU-USUARIO/geih-pobreza-clasificacion.git
cd geih-pobreza-clasificacion

# Instalar dependencias
pip install -r requirements.txt
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
