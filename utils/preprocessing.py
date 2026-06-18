# ============================================================
# utils/preprocessing.py
# Funciones de preprocesamiento reutilizables
# ============================================================

# Impotamos las librerías necesarias para el preprocesamiento de datos, incluyendo numpy y pandas para manipulación de datos, y varias clases de sklearn para construir pipelines de transformación.
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# --- CONFIGURACIÓN DE JERARQUÍAS ACTUARIALES ---
# Define explícitamente el orden lógico del nivel académico, de menor a mayor preparación
ORDEN_NIVEL_ESTUDIOS = ["Secundaria", "Preparatoria", "Licenciatura", "Posgrado"]
# Define explícitamente el orden comercial y de costo de las marcas de vehículos, de menor a mayor valor
ORDEN_SEGMENTO_MARCA = ["Economico", "Medio", "Premium"]
# Junta ambas listas jerárquicas en una sola estructura para alimentar el codificador ordinal más adelante
CATEGORIAS_ORDINALES = [ORDEN_NIVEL_ESTUDIOS, ORDEN_SEGMENTO_MARCA]

# --- CLASIFICACIÓN DE COLUMNAS POR NATURALEZA ---
# Lista con todas las variables cuantitativas (números continuos, conteos y banderas lógicas ya mapeadas)
NUMERIC_COLS = [
    "edad_conductor", "antiguedad_cliente_anios", "log_ingreso",
    "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
    "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
    "edad_vehiculo_anios", "dias_hasta_renovacion", "puntaje_riesgo_zona",
    "numero_siniestros_12m", "km_por_anio_vehiculo",
    "tiene_gps", "asistencia_vial", "mantenimiento_al_dia",
]
# Lista con variables cualitativas sin un orden lógico interno (textos puros que representan categorías independientes)
NOMINAL_COLS = [
    "sexo", "estado_civil", "ocupacion", "zona_residencia", "region",
    "tipo_vehiculo", "uso_vehiculo", "metodo_pago", "canal_venta",
]
# Lista con variables cualitativas que sí poseen una jerarquía o escala de valor establecida
ORDINAL_COLS = ["nivel_estudios", "segmento_marca"]


def ingenieria_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica la ingenieria de variables al DataFrame:
    - Codifica binarias (Si/No -> 1/0)
    - Crea km_por_anio_vehiculo
    - Crea log_ingreso
    Retorna una copia con las variables nuevas.
    """
    # # Saca una copia limpia de la base de datos para no alterar el archivo original en la memoria de la computadora
    datos = df.copy()

    # # Ciclo que recorre las columnas cualitativas binarias para transformarlas a un formato que entiendan los modelos de machine learning
    for col in ["tiene_gps", "asistencia_vial", "mantenimiento_al_dia"]:
        # # Valida si la columna está presente en la base de datos para evitar errores de ejecución
        if col in datos.columns:
            # # Mapea y sustituye los textos "Si" por el número 1, y los "No" por el número 0
            datos[col] = datos[col].map({"Si": 1, "No": 0})

    # # --- CREACIÓN DE NUEVOS INDICADORES DE RIESGO ---
    # # Calcula la intensidad de uso anual del auto dividiendo los kilómetros entre la edad del carro (+1 para evitar divisiones entre cero)
    datos["km_por_anio_vehiculo"] = (
        datos["km_anuales"] / (datos["edad_vehiculo_anios"] + 1)
    )

    # # Obtiene la mediana estadística de la columna de ingresos mensuales para usarla como relleno de emergencia
    mediana_ing = datos["ingreso_mensual_mxn"].median()
    # # Aplica una transformación logarítmica (log(x+1)) al ingreso, rellenando primero los nulos con la mediana. 
    # # Esto ayuda a suavizar valores exageradamente altos (sesgo) para que no afecten a los modelos lineales.
    datos["log_ingreso"] = np.log1p(
        datos["ingreso_mensual_mxn"].fillna(mediana_ing)
    )

    # # Devuelve la nueva tabla con los datos ya transformados e indicadores listos
    return datos


def preparar_X_y(df: pd.DataFrame):
    """
    A partir del DataFrame original, aplica ingenieria de variables,
    separa las columnas objetivo y retorna X, y_reg, y_clf y las listas
    de columnas por tipo.
    """
    # # Ejecuta la función de ingeniería de variables explicada arriba sobre la base de datos de entrada
    datos = ingenieria_variables(df)

    # # Separa y guarda la variable objetivo continua (para el modelo de regresión de costos financieros)
    y_reg = datos["costo_esperado_anual_mxn"]
    # # Separa y guarda la variable objetivo binaria (para el modelo de clasificación de selección de riesgo)
    y_clf = datos["riesgo_alto"]

    # # Define la lista negra de columnas que deben ser eliminadas del grupo de predictores para evitar fugas de información
    columnas_excluir = [
        "costo_esperado_anual_mxn", "riesgo_alto",
        "clase_costo", "ingreso_mensual_mxn",
    ]
    # # Remueve las columnas especificadas en la lista anterior de la matriz de variables independientes (X)
    X = datos.drop(columns=columnas_excluir, errors="ignore")

    # # Filtra las listas maestras de columnas quedándose únicamente con aquellas que sobrevivieron y existen dentro de X
    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    nom_cols = [c for c in NOMINAL_COLS if c in X.columns]
    ord_cols = [c for c in ORDINAL_COLS if c in X.columns]

    # # Retorna la matriz de predictores, los dos objetivos y los nombres de las columnas ordenados por tipo
    return X, y_reg, y_clf, num_cols, nom_cols, ord_cols


def construir_preprocessor(numeric_cols, nominal_cols, ordinal_cols):
    """
    Construye el ColumnTransformer con tres pipelines:
    - Numericas:  imputacion por mediana + StandardScaler
    - Nominales:  imputacion por moda + OneHotEncoder
    - Ordinales:  imputacion por moda + OrdinalEncoder (con orden justificado)
    """
    # # --- PIPELINE 1: PASOS PARA DATOS NUMÉRICOS ---
    pipeline_num = Pipeline([
        # # Si encuentra celdas vacías, las rellena automáticamente con la mediana de esa columna
        ("imputer", SimpleImputer(strategy="median")),
        # # Resta la media y divide entre la desviación estándar para que todas las variables numéricas queden en la misma escala (media=0, var=1)
        ("scaler",  StandardScaler()),
    ])
    
    # # --- PIPELINE 2: PASOS PARA DATOS NOMINALES (TEXTO SIN ORDEN) ---
    pipeline_nom = Pipeline([
        # # Si encuentra un dato vacío en los textos nominales, lo rellena con el valor más frecuente (la moda)
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # # Convierte el texto en columnas de ceros y unos. Si en el examen aparece una categoría desconocida, la ignora en lugar de tronar
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    
    # # --- PIPELINE 3: PASOS PARA DATOS ORDINALES (TEXTO CON JERARQUÍA) ---
    pipeline_ord = Pipeline([
        # # Si encuentra celdas vacías, las rellena con el valor de texto más común (la moda)
        ("imputer",  SimpleImputer(strategy="most_frequent")),
        # # Transforma el texto a números respetando las listas jerárquicas declaradas arriba. Si ve una categoría nueva, le asigna -1
        ("ordinal",  OrdinalEncoder(
            categories=CATEGORIAS_ORDINALES,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    # # --- ENSAMBLE INTEGRAL DE PROCESAMIENTO ---
    # # Integra los tres pipelines especializados en una sola directiva estructurada, asignando a cada uno su respectivo grupo de columnas
    preprocessor = ColumnTransformer(transformers=[
        ("num", pipeline_num, numeric_cols),
        ("nom", pipeline_nom, nominal_cols),
        ("ord", pipeline_ord, ordinal_cols),
    ])
    
    # # Devuelve la directiva de preprocesamiento lista para ser acoplada a cualquier algoritmo de Machine Learning
    return preprocessor


def discretizar_edad(df: pd.DataFrame, col: str = "edad_conductor") -> pd.Series:
    """
    Discretiza la edad del conductor en cuatro rangos interpretables.
    """
    # # Define los límites numéricos de los cortes de edad (0-25, 25-35, 35-50, 50-100)
    bins = [0, 25, 35, 50, 100]
    # # Define las etiquetas textuales que se le asignarán a cada uno de los bloques definidos por los cortes
    etiq = ["Joven (18-25)", "Adulto joven (26-35)", "Adulto (36-50)", "Mayor (51+)"]
    # # Corta la columna de edades continuas convirtiéndola en una serie de grupos categóricos bien segmentados
    return pd.cut(df[col], bins=bins, labels=etiq, right=True)