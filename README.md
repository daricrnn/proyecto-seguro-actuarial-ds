# Sistema Actuarial de Prediccion de Riesgo y Costo Esperado en Seguros de Automovil

**Universidad Michoacana de San Nicolas de Hidalgo (UMSNH)**
Materia: Calculo numerico y analisis de datos con algoritmos e inteligencia artificial — 8vo Semestre
Alumnas: Solanje Aide Salgado Mendez | Darina Calderon Rivera
Profesor: Dr. Jose Alberto Guzman Torres

---

## Descripcion

Aplicacion en Streamlit que permite explorar la base de datos de polizas de seguros de automovil,
entrenar modelos de machine learning para estimar el costo esperado anual y clasificar polizas de
riesgo alto, visualizar resultados y simular predicciones para polizas nuevas.

---

## Estructura del proyecto

```
proyecto_seguro_actuarial/
|-- app.py                          # Aplicacion principal de Streamlit
|-- requirements.txt                # Dependencias del proyecto
|-- README.md                       # Este archivo
|-- data/
|   `-- seguro_auto_actuarial.csv   # Base de datos (sintetica, academica)
|-- notebooks/
|   `-- 01_eda_modelado.ipynb       # Notebook de exploracion y modelado
|-- models/
|   |-- modelo_regresion.joblib     # Random Forest Regressor entrenado
|   `-- modelo_clasificacion.joblib # Random Forest Classifier entrenado
|-- utils/
|   |-- preprocessing.py            # Funciones de preprocesamiento
|   `-- plots.py                    # Funciones de visualizacion
`-- assets/
    `-- logo_umsnh.png              # Logo institucional (opcional)
```

---

## Requisitos

- Python 3.10 o superior
- Las librerias necesarias estan en `requirements.txt`

---

## Instalacion

1. Clona o descomprime el proyecto en tu equipo.

2. Crea un entorno virtual (recomendado):

```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows
```

3. Instala las dependencias:

```bash
pip install -r requirements.txt
```

---

## Ejecucion

Desde la carpeta raiz del proyecto:

```bash
streamlit run app.py
```

La app se abrira automaticamente en tu navegador en `http://localhost:8501`.

---

## Uso de la aplicacion

La app cuenta con ocho secciones accesibles desde el menu lateral:

| Seccion | Contenido |
|---|---|
| Inicio | Contexto del problema, diccionario de variables |
| Exploracion de datos | EDA, histogramas, boxplots, correlaciones, balance de clases |
| Preprocesamiento | Ingenieria de variables, imputacion, codificacion, escalamiento |
| Reduccion de dimensionalidad | PCA con 2 componentes, varianza explicada |
| Modelado | Regresion y clasificacion, metricas, importancia de variables |
| Simulador actuarial | Formulario para prediccion de polizas nuevas |
| Imagenes | Carga de imagen con transformaciones basicas |
| Conclusiones | Hallazgos, limitaciones y recomendaciones |

---

## Modelos incluidos

Los archivos `.joblib` en la carpeta `models/` contienen los modelos Random Forest
preentrenados. La app los puede usar directamente o re-entrenarlos desde la interfaz.

- `modelo_regresion.joblib` — RandomForestRegressor para `costo_esperado_anual_mxn`
- `modelo_clasificacion.joblib` — RandomForestClassifier para `riesgo_alto`

---

## Notas

- La base de datos es sintetica y fue disenada exclusivamente para fines academicos.
  No contiene datos personales reales.
- Los modelos se entrenan con `random_state=42` y division 80/20 (entrenamiento/prueba).
- Para clasificacion se usa `class_weight='balanced'` por el desbalance de clases (~15% positivos).
- El logo de la universidad (`assets/logo_umsnh.png`) es opcional; si no existe, la app
  muestra un placeholder institucional.

---

## Dependencias principales

| Libreria | Version minima | Uso |
|---|---|---|
| streamlit | 1.32.0 | Interfaz web |
| pandas | 2.0.0 | Manejo de datos |
| numpy | 1.24.0 | Algebra lineal |
| scikit-learn | 1.3.0 | Modelos ML y preprocesamiento |
| matplotlib | 3.7.0 | Visualizaciones |
| seaborn | 0.12.0 | Heatmaps y graficas estadisticas |
| Pillow | 10.0.0 | Procesamiento de imagenes |
| joblib | 1.3.0 | Serializacion de modelos |
