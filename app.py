# ============================================================================
# app.py
# Sistema Actuarial de Predicción de Riesgo y Costo Esperado
# en Seguros de Automóvil
#
# Universidad Michoacana de San Nicolás de Hidalgo
# Licenciatura en Actuaría y Ciencias de Datos
# Materia: Cálculo numérico y análisis de datos con
#          algoritmos e inteligencia artificial
# grado: 8vo Semestre
#
# Alumnas: Solanje Aide Salgado Méndez & 
#          Darina Calderón Rivera
# Profesor: Dr. José Alberto Guzmán Torres
# ============================================================================

# Importamos librerías 
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from PIL import Image, ImageFilter, ImageEnhance

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURACION GENERAL DE LA PAGINA
# ============================================================
st.set_page_config(
    page_title="Sistema Actuarial | UMSNH",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# ESTILOS CSS INSTITUCIONALES
# Paleta de colores del logo de la  UMSNH:
#   Azul Oscuro : #003087
#   Rojo/Guinda : #C8102E
#   Dorado      : #C9A84C
#   Blanco      : #FFFFFF
# ============================================================
st.markdown(
    """
<style>
    /* --- Fondo y tipografia --- */
    .main { background-color: #FFFFFF; font-family: 'Segoe UI', sans-serif; }

    /* --- Sidebar --- */
    [data-testid="stSidebar"] { background-color: #003087; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    /* --- Navegacion: botones rectangulares blanco/dorado --- */
    div[data-testid="stRadio"] { gap: 0px; }
    div[data-testid="stRadio"] > div { display: flex; flex-direction: column; gap: 5px; }
    div[data-testid="stRadio"] label {
        background-color: #FFFFFF !important;
        border-radius: 6px !important;
        padding: 8px 14px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        cursor: pointer !important;
        transition: background-color 0.2s ease !important;
        width: 100% !important;
    }
    div[data-testid="stRadio"] label > div:first-child { display: none !important; }
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] label span,
    div[data-testid="stRadio"] label div {
        color: #000000 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background-color: #C9A84C !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) p,
    div[data-testid="stRadio"] label:has(input:checked) span,
    div[data-testid="stRadio"] label:has(input:checked) div {
        color: #FFFFFF !important;
    }

    /* --- Titulos --- */
    h1 { color: #003087; border-bottom: 3px solid #C9A84C; padding-bottom: 8px; }
    h2 { color: #003087; }
    h3 { color: #C8102E; }

    /* --- Separador dorado --- */
    hr { border: none; border-top: 2px solid #C9A84C; margin: 22px 0; }

    /* --- Encabezado institucional --- */
    .bloque-institucional {
        background-color: #003087;
        color: #FFFFFF;
        padding: 22px 28px;
        border-radius: 6px;
        border-left: 6px solid #C9A84C;
        margin-bottom: 20px;
    }
    .bloque-institucional h2 { color: #C9A84C; margin: 0 0 8px 0; font-size: 20px; }
    .bloque-institucional p  { color: #FFFFFF; margin: 3px 0; font-size: 14px; }

    /* --- Tarjeta de métrica --- */
    .tarjeta {
        background-color: #F0F4FF;
        border-left: 5px solid #003087;
        padding: 14px 18px;
        border-radius: 4px;
        margin: 8px 0;
    }
    .tarjeta .valor   { font-size: 26px; font-weight: bold; color: #003087; }
    .tarjeta .etiqueta { font-size: 13px; color: #555555; margin-bottom: 4px; }
    .tarjeta p        { font-size: 13px; color: #444444; margin: 6px 0 0 0; }

    /* --- Tarjeta de resultado (riesgo) --- */
    .tarjeta-riesgo-alto {
        background-color: #C8102E; padding: 14px 18px; border-radius: 4px; margin: 8px 0;
    }
    .tarjeta-riesgo-normal {
        background-color: #003087; padding: 14px 18px; border-radius: 4px; margin: 8px 0;
    }
    .tarjeta-riesgo-alto .valor,
    .tarjeta-riesgo-normal .valor   { font-size: 22px; font-weight: bold; color: #FFFFFF; }
    .tarjeta-riesgo-alto .etiqueta,
    .tarjeta-riesgo-normal .etiqueta { font-size: 13px; color: #FFFFFF; margin-bottom: 4px; }

   /* --- Notas y alertas --- */
    .nota-dorada {
        background-color: #FFF8E1;
        border-left: 5px solid #C9A84C;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 14px;
        color: #000000 !important;
        margin: 10px 0;
    }
    .nota-dorada p, .nota-dorada span, .nota-dorada b,
    .nota-dorada strong, .nota-dorada * {
        color: #000000 !important;
    }
    .nota-dorada code {
        background-color: #EDD97A !important;
        color: #000000 !important;
        padding: 2px 5px;
        border-radius: 3px;
        font-size: 13px;
    }
    .nota-roja {
        background-color: #FDECEA;
        border-left: 5px solid #C8102E;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 14px;
        color: #000000 !important;
        margin: 10px 0;
    }
    .nota-roja p, .nota-roja span, .nota-roja b,
    .nota-roja strong, .nota-roja * {
        color: #000000 !important;
    }
    .nota-roja code {
        background-color: #F5B8B8 !important;
        color: #000000 !important;
        padding: 2px 5px;
        border-radius: 3px;
        font-size: 13px;
    }

    /* --- Botones: blanco en reposo, dorado al presionar --- */
    div.stButton > button {
        background-color: #FFFFFF;
        color: #000000;
        border: 2px solid #003087;
        border-radius: 4px;
        padding: 8px 24px;
        font-weight: 600;
        font-size: 14px;
        transition: background-color 0.2s ease;
    }
    div.stButton > button:hover,
    div.stButton > button:active,
    div.stButton > button:focus {
        background-color: #C9A84C;
        color: #000000;
        border: 2px solid #C9A84C;
    }

    /* --- Footer del sidebar --- */
    .footer-sidebar {
        color: #C9A84C !important;
        font-size: 11px;
        text-align: center;
        margin-top: 28px;
        line-height: 1.6;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# RUTAS Y CONSTANTES
# ============================================================
RUTA_DATOS = os.path.join("data", "seguro_auto_actuarial.csv")

# Orden justificado para variables ordinales
ORDEN_NIVEL_ESTUDIOS = ["Secundaria", "Preparatoria", "Licenciatura", "Posgrado"]
ORDEN_SEGMENTO_MARCA = ["Economico", "Medio", "Premium"]
CATEGORIAS_ORDINALES = [ORDEN_NIVEL_ESTUDIOS, ORDEN_SEGMENTO_MARCA]


# ============================================================
# FUNCIONES DE CARGA Y PREPROCESAMIENTO
# ============================================================

@st.cache_data
def cargar_datos(ruta: str) -> pd.DataFrame:
    """Carga el CSV de pólizas. El índice es poliza_id."""
    df = pd.read_csv(ruta, index_col=0)
    return df


@st.cache_data
def preparar_features(df: pd.DataFrame):
    """
    Genera variables nuevas, codifica binarias y separa
    las columnas por tipo para construir el ColumnTransformer.
    Retorna X, y_reg, y_clf y las listas de columnas por tipo.
    """
    datos = df.copy()

    # Codificación de variables binarias Si/No -> 1/0
    for col in ["tiene_gps", "asistencia_vial", "mantenimiento_al_dia"]:
        if col in datos.columns:
            datos[col] = datos[col].map({"Si": 1, "No": 0})

    # Variable nueva: intensidad de uso del vehículo
    datos["km_por_anio_vehiculo"] = (
        datos["km_anuales"] / (datos["edad_vehiculo_anios"] + 1)
    )

    # Variable nueva: logaritmo del ingreso (reduce asimetría positiva)
    mediana_ingreso = datos["ingreso_mensual_mxn"].median()
    datos["log_ingreso"] = np.log1p(
        datos["ingreso_mensual_mxn"].fillna(mediana_ingreso)
    )

    # Variables objetivo
    y_reg = datos["costo_esperado_anual_mxn"]
    y_clf = datos["riesgo_alto"]

    # Columnas que no son predictores
    columnas_excluir = [
        "costo_esperado_anual_mxn",
        "riesgo_alto",
        "clase_costo",
        "ingreso_mensual_mxn",  # sustituida por log_ingreso
    ]
    X = datos.drop(columns=columnas_excluir, errors="ignore")

    # Definicion de grupos de variables por tipo de tratamiento
    numeric_cols = [
        "edad_conductor",
        "antiguedad_cliente_anios",
        "log_ingreso",
        "score_crediticio",
        "prima_mensual_mxn",
        "suma_asegurada_mxn",
        "deducible_pct",
        "historial_siniestros_3_anios",
        "km_anuales",
        "edad_vehiculo_anios",
        "dias_hasta_renovacion",
        "puntaje_riesgo_zona",
        "numero_siniestros_12m",
        "km_por_anio_vehiculo",
        "tiene_gps",
        "asistencia_vial",
        "mantenimiento_al_dia",
    ]
    nominal_cols = [
        "sexo",
        "estado_civil",
        "ocupacion",
        "zona_residencia",
        "region",
        "tipo_vehiculo",
        "uso_vehiculo",
        "metodo_pago",
        "canal_venta",
    ]
    ordinal_cols = ["nivel_estudios", "segmento_marca"]

    # Filtrar solo las columnas que realmente existen en X
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    nominal_cols = [c for c in nominal_cols if c in X.columns]
    ordinal_cols = [c for c in ordinal_cols if c in X.columns]

    return X, y_reg, y_clf, numeric_cols, nominal_cols, ordinal_cols


def construir_preprocessor(numeric_cols, nominal_cols, ordinal_cols):
    """
    Construye el ColumnTransformer con las tres pipelines de transformación.
    Se ajusta únicamente con datos de entrenamiento para evitar fuga de información.
    """
    pipeline_numericas = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    pipeline_nominales = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pipeline_ordinales = Pipeline(steps=[
        ("imputer",  SimpleImputer(strategy="most_frequent")),
        ("ordinal",  OrdinalEncoder(
            categories=CATEGORIAS_ORDINALES,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", pipeline_numericas, numeric_cols),
        ("nom", pipeline_nominales, nominal_cols),
        ("ord", pipeline_ordinales, ordinal_cols),
    ])

    return preprocessor


@st.cache_data
def entrenar_regresion(_X, y, numeric_cols, nominal_cols, ordinal_cols):
    """
    Entrena cinco modelos de regresión y retorna métricas y pipelines ajustados.
    Division: 80% entrenamiento / 20% prueba con random_state=42.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        _X, y, test_size=0.2, random_state=42
    )
    preprocessor = construir_preprocessor(numeric_cols, nominal_cols, ordinal_cols)

    modelos = {
        "Regresión Lineal":    LinearRegression(),
        "Ridge":               Ridge(alpha=1.0),
        "Lasso":               Lasso(alpha=10.0, max_iter=5000),
        "Árbol de Decisión":   DecisionTreeRegressor(
                                   max_depth=5, min_samples_leaf=15, random_state=42
                               ),
        "Random Forest":       RandomForestRegressor(
                                   n_estimators=150, max_depth=8, random_state=42
                               ),
    }

    resultados = {}
    pipelines  = {}

    for nombre, modelo in modelos.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("modelo", modelo),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        resultados[nombre] = {
            "MAE":  round(mean_absolute_error(y_test, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
            "R2":   round(r2_score(y_test, y_pred), 4),
        }
        pipelines[nombre] = pipe

    return resultados, pipelines, X_train, X_test, y_train, y_test


@st.cache_data
def entrenar_clasificacion(_X, y, numeric_cols, nominal_cols, ordinal_cols):
    """
    Entrena dos modelos de clasificación para riesgo_alto.
    Usa class_weight='balanced' para compensar el desbalance (~15% positivos).
    Se aplica stratify=y para conservar la proporción de clases en ambos conjuntos.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        _X, y, test_size=0.2, random_state=42, stratify=y
    )
    preprocessor = construir_preprocessor(numeric_cols, nominal_cols, ordinal_cols)

    modelos = {
        "Árbol de Decisión": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10,
            class_weight="balanced", random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8,
            class_weight="balanced", random_state=42,
        ),
    }

    resultados = {}
    pipelines  = {}
    matrices   = {}

    for nombre, modelo in modelos.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("modelo", modelo),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        resultados[nombre] = {
            "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "Precisión": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        }
        pipelines[nombre] = pipe
        matrices[nombre]  = confusion_matrix(y_test, y_pred)

    return resultados, pipelines, matrices, X_train, X_test, y_train, y_test


# ============================================================
# COMPONENTE: SIDEBAR DE NAVEGACION
# ============================================================
def renderizar_sidebar() -> str:
    with st.sidebar:
        # Contenedor del logo institucional
        logo_path = os.path.join("assets", "logo_umsnh.png")
        if os.path.exists(logo_path):
            st.image(logo_path, use_container_width=True)
        else:
            st.markdown(
                """
                <div style="text-align:center; padding:12px 8px;
                            border:2px solid #C9A84C; border-radius:6px;
                            background-color:#002060; margin-bottom:14px;">
                    <p style="color:#C9A84C; font-weight:bold;
                              font-size:15px; margin:0 0 4px 0;">UMSNH</p>
                    <p style="color:#FFFFFF; font-size:11px; margin:0;">
                        Universidad Michoacana<br>de San Nicolás de Hidalgo
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            "<p style='font-size:13px; font-weight:bold; color:#C9A84C;'>"
            "Exploración</p>",
            unsafe_allow_html=True,
        )

        seccion = st.radio(
            label="",
            options=[
                "Inicio",
                "Exploración de datos",
                "Preprocesamiento",
                "Reducción de dimensionalidad",
                "Modelado",
                "Simulador actuarial",
                "Imágenes",
                "Conclusiones",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            """
            <div class="footer-sidebar">
                <p>Actuaría y Ciencia de Datos<br>8vo Semestre — </p>
                <p>Solanje Aide Salgado Méndez<br>Darina Calderón Rivera</p>
                <p>Dr. José Alberto Guzmán Torres</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return seccion


# ============================================================
# PAGINA 1: INICIO
# ============================================================
def pagina_inicio():
    st.title("Sistema Actuarial de Predicción de Riesgo y Costo Esperado en Seguros de Automóvil")

    st.markdown(
        """
        <div class="bloque-institucional">
            <h2>Universidad Michoacana de San Nicolás de Hidalgo</h2>
            <p><b>Materia:</b> Cálculo numérico y análisis de datos con algoritmos e inteligencia artificial</p>
            <p><b>Profesor:</b> Dr. José Alberto Guzmán Torres</p>
            <p><b>Alumnas:</b> Solanje Aide Salgado Méndez &nbsp;|&nbsp; Darina Calderón Rivera</p>
            <p><b>Semestre:</b> Octavo &mdash; Actuaría y Ciencia de Datos</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Contexto")
        st.write(
            """
            Una aseguradora de automóviles requiere una herramienta interna para
            analizar su cartera de pólizas y apoyar la toma de decisiones actuariales.
            El problema es dual:

            - **Estimar el costo esperado anual** de siniestros para cada póliza, lo
              que permite una tarificación más precisa y equitativa.
            - **Clasificar si una póliza pertenece al grupo de riesgo alto**, lo que
              permite priorizar acciones de prevención o ajuste de prima.

            Para esto se utiliza una base de datos sintética con 1,500 registros y
            31 columnas, que incluye variables del conductor, el vehículo, el contrato
            y el historial de siniestros.
            """
        )

        st.subheader("Objetivo del proyecto")
        st.write(
            """
            Desarrollar una aplicación funcional en Streamlit que permita explorar y
            limpiar los datos, entrenar y comparar modelos de machine learning para
            regresión y clasificación, visualizar resultados e interpretar variables
            relevantes, y simular predicciones para pólizas nuevas.
            """
        )

    with col2:
        st.subheader("Variables objetivo")
        st.markdown(
            """
            <div class="tarjeta">
                <div class="etiqueta">Variable de regresión</div>
                <div class="valor">costo_esperado_anual_mxn</div>
                <p>Costo anual esperado de siniestros por póliza. Se predice
                con modelos de regresión.</p>
            </div>
            <div class="tarjeta">
                <div class="etiqueta">Variable de clasificación</div>
                <div class="valor">riesgo_alto</div>
                <p>Indica si la póliza pertenece al grupo de mayor riesgo (1)
                o no (0). La clase positiva representa aproximadamente el 15%
                de los registros.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Base de datos")
        st.write(
            """
            - **Archivo:** seguro_auto_actuarial.csv
            - **Registros:** 1,500
            - **Columnas:** 31
            - **Tipo:** Sintética y académica, sin datos personales reales
            """
        )

    st.markdown("---")
    st.subheader("Diccionario de variables")

    diccionario = pd.DataFrame(
        {
            "Variable": [
                "poliza_id", "edad_conductor", "sexo", "estado_civil",
                "nivel_estudios", "ocupacion", "zona_residencia", "region",
                "antiguedad_cliente_anios", "ingreso_mensual_mxn",
                "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
                "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
                "edad_vehiculo_anios", "tipo_vehiculo", "uso_vehiculo",
                "segmento_marca", "metodo_pago", "canal_venta",
                "tiene_gps", "asistencia_vial", "mantenimiento_al_dia",
                "dias_hasta_renovacion", "puntaje_riesgo_zona",
                "numero_siniestros_12m", "costo_esperado_anual_mxn",
                "riesgo_alto", "clase_costo",
            ],
            "Tipo": [
                "ID", "Numérica", "Nominal", "Nominal",
                "Ordinal", "Nominal", "Nominal", "Nominal",
                "Numérica", "Numérica", "Numérica", "Numérica",
                "Numérica", "Numérica", "Numérica", "Numérica",
                "Numérica", "Nominal", "Nominal", "Ordinal",
                "Nominal", "Nominal", "Binaria", "Binaria",
                "Binaria", "Numérica", "Numérica", "Numérica",
                "Objetivo Reg.", "Objetivo Clf.", "Categórica derivada",
            ],
            "Descripción": [
                "Identificador de póliza. No se usa como predictor.",
                "Edad del conductor principal en años.",
                "Sexo declarado del conductor.",
                "Estado civil del titular de la póliza.",
                "Escolaridad — ordinal: Secundaria < Preparatoria < Licenciatura < Posgrado.",
                "Actividad principal del conductor. Tiene valores faltantes.",
                "Tipo de zona: Urbana, Suburbana o Rural.",
                "Region geografica sintética de residencia.",
                "Años como cliente de la aseguradora.",
                "Ingreso mensual estimado en MXN. Tiene faltantes y outliers.",
                "Puntaje crediticio sintetico. Tiene valores faltantes.",
                "Prima mensual de la póliza en MXN.",
                "Monto asegurado del vehículo en MXN.",
                "Porcentaje de deducible aplicable al siniestro.",
                "Número de siniestros reportados en los ultimos 3 años.",
                "Kilómetros recorridos al año.",
                "Antigüedad del vehículo en años.",
                "Tipo de vehículo: Sedan, SUV, Pickup, Compacto o Deportivo.",
                "Uso declarado: Particular, Trabajo o Taxi/Plataforma.",
                "Segmento de marca — ordinal: Economico < Medio < Premium.",
                "Modalidad de pago: Mensual, Trimestral o Anual.",
                "Canal de adquisición: Agente, Online, Banco o Broker.",
                "Indica si el vehículo cuenta con GPS instalado.",
                "Indica si la póliza incluye asistencia vial.",
                "Indica si el vehículo tiene mantenimiento al dia. Tiene faltantes.",
                "Dias restantes para la renovacion de la póliza.",
                "Puntaje numérico de riesgo de la zona. Tiene valores faltantes.",
                "Número de siniestros observados en los ultimos 12 meses.",
                "Costo anual esperado de siniestros. Variable objetivo de regresión.",
                "Indica si la póliza es de riesgo alto. Variable objetivo de clasificación.",
                "Clase derivada del costo: Bajo, Medio o Alto.",
            ],
        }
    )
    st.dataframe(diccionario, use_container_width=True, height=420)


# ============================================================
# PAGINA 2: EXPLORACION DE DATOS
# ============================================================
def pagina_exploracion(df: pd.DataFrame):
    st.title("Exploración de datos")
    st.write(
        """
        Se revisan las dimensiones, tipos de variables, valores faltantes,
        distribuciones, outliers, correlaciones y el balance de las variables
        objetivo antes de aplicar cualquier transformación.
        """
    )

    st.markdown("---")
    st.subheader("Vista previa de la base de datos")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Registros", df.shape[0])
    c2.metric("Columnas", df.shape[1])
    c3.metric("Variables con faltantes", int(df.isnull().any().sum()))

    # ============================================================================
    # NOTA EXPLICATIVA: ORIGEN Y NATURALEZA DE LOS DATOS (¡AQUÍ QUEDA PERFECTO!)
    # ============================================================================
    st.markdown(
        """
        <div class='nota-dorada'>
            <strong>Origen y naturaleza de los datos:</strong><br>
            El archivo <code>seguro_auto_actuarial.csv</code> contiene una base de datos 
            <strong>sintética</strong> que fue diseñada de forma exclusiva para este proyecto. 
            El portafolio cuenta con un volumen controlado de <strong>1,500 registros</strong> 
            y <strong>31 columnas</strong> de información analítica. Al tratarse de un entorno 
            simulado con fines académicos, <strong>no contiene datos personales reales</strong>, 
            sensibles o confidenciales de clientes, garantizando el cumplimiento de los estándares 
            de privacidad y gobierno de datos.
        </div>
        """, 
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.subheader("Tipos de variables y valores faltantes")

    resumen = pd.DataFrame({
        "Tipo de dato":           df.dtypes.astype(str),
        "Valores faltantes":      df.isnull().sum(),
        "Porcentaje faltante (%)": (df.isnull().sum() / len(df) * 100).round(2),
        "Valores unicos":         df.nunique(),
    })
    st.dataframe(resumen, use_container_width=True)

    st.markdown(
        """
        <div class="nota-dorada">
        Las variables con mayor porcentaje de faltantes son
        <b>ingreso_mensual_mxn</b>, <b>score_crediticio</b>,
        <b>puntaje_riesgo_zona</b> y <b>mantenimiento_al_dia</b>.
        Estas seran imputadas con estrategias justificadas en la seccion de preprocesamiento.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("Estadisticas descriptivas — variables numéricas")
    vars_num = df.select_dtypes(include=[np.number]).columns.tolist()
    st.dataframe(df[vars_num].describe().T.round(2), use_container_width=True)

    st.markdown("---")
    st.subheader("Distribución de variables numéricas (histogramas)")

    vars_hist = [
        "edad_conductor", "antiguedad_cliente_anios", "ingreso_mensual_mxn",
        "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
        "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
        "edad_vehiculo_anios", "dias_hasta_renovacion", "puntaje_riesgo_zona",
        "numero_siniestros_12m", "costo_esperado_anual_mxn", "riesgo_alto",
    ]
    vars_hist = [v for v in vars_hist if v in df.columns]

    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    axes = axes.flatten()
    for i, var in enumerate(vars_hist):
        axes[i].hist(df[var].dropna(), bins=30, color="#003087",
                     edgecolor="#FFFFFF", alpha=0.88)
        axes[i].set_title(var, fontsize=9, color="#003087", fontweight="bold")
        axes[i].set_ylabel("Frecuencia", fontsize=8)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)
    plt.suptitle("Histogramas de variables numéricas",
                 fontsize=13, color="#003087", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.write(
        """
        La variable **costo_esperado_anual_mxn** presenta valores extremos que
        corresponden a pólizas con siniestros de alta severidad. El
        **ingreso_mensual_mxn** muestra asimetría positiva marcada, lo que
        justifica una transformación logaritmica antes del modelado.
        """
    )

    st.markdown("---")
    st.subheader("Detección visual de outliers — Boxplots")

    vars_box = [
        "edad_conductor", "antiguedad_cliente_anios", "ingreso_mensual_mxn",
        "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
        "historial_siniestros_3_anios", "km_anuales", "edad_vehiculo_anios",
        "puntaje_riesgo_zona", "numero_siniestros_12m",
    ]
    vars_box = [v for v in vars_box if v in df.columns]

    fig, axes = plt.subplots(3, 4, figsize=(18, 13))
    axes = axes.flatten()
    for i, var in enumerate(vars_box):
        axes[i].boxplot(
            df[var].dropna(), patch_artist=True,
            boxprops=dict(facecolor="#003087", color="#003087"),
            medianprops=dict(color="#C9A84C", linewidth=2),
            whiskerprops=dict(color="#003087"),
            capprops=dict(color="#003087"),
            flierprops=dict(marker="o", color="#C8102E", alpha=0.45, markersize=4),
        )
        axes[i].set_title(var, fontsize=9, color="#003087", fontweight="bold")
        axes[i].set_ylabel("Valor", fontsize=8)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)
    for j in range(len(vars_box), len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Boxplots: identificacion de valores atipicos",
                 fontsize=13, color="#003087", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.write(
        """
        Se detectan valores atipicos en las 11 variables predictoras numericas mediante el método IQR.
        Las variables con mayor concentración de outliers son **numero_siniestros_12m** (12.33%),
        **prima_mensual_mxn** (9.93%) y **suma_asegurada_mxn** (5.93%). En el contexto de una
        cartera de seguros estos valores extremos son reales y no errores, por lo que se opta por
        conservarlos. Se aplica **StandardScaler** en el pipeline para reducir el efecto de escala
        sin eliminar la variabilidad real. La variable **ingreso_mensual_mxn** recibe además una
        transformación **log1p** para corregir su asimetría.
        """
    )

    st.markdown("---")
    st.subheader("Matriz de correlación de Pearson")

    vars_corr = [
        "edad_conductor", "antiguedad_cliente_anios", "ingreso_mensual_mxn",
        "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
        "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
        "edad_vehiculo_anios", "dias_hasta_renovacion", "puntaje_riesgo_zona",
        "numero_siniestros_12m", "costo_esperado_anual_mxn", "riesgo_alto",
    ]
    vars_corr = [v for v in vars_corr if v in df.columns]
    mat_corr = df[vars_corr].corr(method="pearson", numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(mat_corr, dtype=bool))
    sns.heatmap(mat_corr, mask=mask, annot=True, fmt=".2f",
                cmap="Blues", ax=ax, linewidths=0.5,
                linecolor="#DDDDDD", annot_kws={"size": 9})
    ax.set_title("Matriz de correlación de Pearson — variables numéricas",
                 fontsize=13, color="#003087", fontweight="bold", pad=14)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.write(
        """
        Las variables con mayor correlación positiva con
        **costo_esperado_anual_mxn** son **numero_siniestros_12m**,
        **historial_siniestros_3_anios** y **suma_asegurada_mxn**, lo
        cual es congruente con la teoria actuarial: el historial de
        siniestros es el principal predictor del costo esperado futuro.
        """
    )

    st.markdown("---")
    st.subheader("Balance de la variable objetivo: riesgo_alto")

    c1, c2 = st.columns(2)
    with c1:
        conteo_riesgo = df["riesgo_alto"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5, 4))
        barras = ax.bar(["Normal (0)", "Alto (1)"],
                        conteo_riesgo.values,
                        color=["#003087", "#C8102E"],
                        edgecolor="white", linewidth=1.2)
        ax.set_title("Balance de clases: riesgo_alto",
                     color="#003087", fontweight="bold")
        ax.set_ylabel("Número de pólizas")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for b in barras:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 4,
                    str(h), ha="center", va="bottom", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        pct_positivo = df["riesgo_alto"].mean() * 100
        st.markdown(
            f"""
            <div class="nota-roja">
                <b>Desbalance de clases detectado</b><br><br>
                La clase positiva (riesgo alto) representa el
                <b>{pct_positivo:.1f}%</b> de las pólizas.<br><br>
                Un clasificador que predijera siempre cero obtendria
                accuracy &gt;85% sin ser util. Por esta razon se usa
                <code>class_weight='balanced'</code> en los modelos de
                clasificación y se reportan <b>Recall</b>, <b>Precisión</b>
                y <b>F1-Score</b> ademas del accuracy.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Distribución por clase de costo")
    orden_costo = ["Bajo", "Medio", "Alto"]
    conteo_costo = df["clase_costo"].value_counts().reindex(orden_costo)
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(conteo_costo.index, conteo_costo.values,
                    color=["#003087", "#C9A84C", "#C8102E"],
                    edgecolor="white", linewidth=1.2)
    ax.set_title("Distribución de pólizas por clase de costo",
                 color="#003087", fontweight="bold")
    ax.set_ylabel("Número de pólizas")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b in barras:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 3,
                str(h), ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ============================================================
# PAGINA 3: PREPROCESAMIENTO
# ============================================================
def pagina_preprocesamiento(df: pd.DataFrame):
    st.title("Preprocesamiento de datos")
    st.write(
        """
        Se documentan y aplican todas las transformaciones necesarias antes
        de entrenar los modelos: ingenieria de variables, imputación de
        faltantes, codificación categórica y escalamiento.
        """
    )

    st.markdown("---")
    st.subheader("1. Ingenieria de variables nuevas")

    datos_eg = df.copy()
    datos_eg["km_por_anio_vehiculo"] = (
        datos_eg["km_anuales"] / (datos_eg["edad_vehiculo_anios"] + 1)
    )
    mediana_ing = datos_eg["ingreso_mensual_mxn"].median()
    datos_eg["log_ingreso"] = np.log1p(
        datos_eg["ingreso_mensual_mxn"].fillna(mediana_ing)
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**km_por_anio_vehiculo = km_anuales / (edad_vehiculo_anios + 1)**")
        st.write(
            """
            Captura la intensidad de uso del vehículo en relación con su
            antigüedad. Un vehículo viejo con muchos kilómetros representa
            un perfil de riesgo distinto al de uno nuevo con el mismo recorrido.
            """
        )
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(datos_eg["km_por_anio_vehiculo"].dropna(), bins=30,
                color="#003087", edgecolor="white")
        ax.set_title("Distribución: km_por_anio_vehiculo",
                     color="#003087", fontsize=10, fontweight="bold")
        ax.set_xlabel("km / (edad + 1)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown("**log_ingreso = log(1 + ingreso_mensual_mxn)**")
        st.write(
            """
            El ingreso mensual presenta asimetría positiva con valores extremos.
            La transformación logaritmica reduce esta asimetría y mejora el
            comportamiento de los modelos lineales al hacer la distribución
            más simétrica.
            """
        )
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(datos_eg["log_ingreso"].dropna(), bins=30,
                color="#C8102E", edgecolor="white")
        ax.set_title("Distribución: log_ingreso",
                     color="#C8102E", fontsize=10, fontweight="bold")
        ax.set_xlabel("log(1 + ingreso)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("2. Discretizacion de edad_conductor")

    bins  = [0, 25, 35, 50, 100]
    etiq  = ["Joven (18-25)", "Adulto joven (26-35)", "Adulto (36-50)", "Mayor (51+)"]
    datos_eg["rango_edad"] = pd.cut(datos_eg["edad_conductor"],
                                    bins=bins, labels=etiq, right=True)

    conteo_edad = datos_eg["rango_edad"].value_counts().reindex(etiq)
    fig, ax = plt.subplots(figsize=(8, 4))
    barras = ax.bar(conteo_edad.index, conteo_edad.values,
                    color=["#C9A84C", "#003087", "#C8102E", "#555555"],
                    edgecolor="white")
    ax.set_title("Pólizas por rango de edad del conductor",
                 color="#003087", fontweight="bold")
    ax.set_ylabel("Número de pólizas")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b in barras:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 2,
                str(h), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("3. Imputación de valores faltantes")

    tabla_imputacion = pd.DataFrame({
        "Variable": [
            "ingreso_mensual_mxn", "score_crediticio",
            "puntaje_riesgo_zona", "ocupacion", "mantenimiento_al_dia",
        ],
        "Tipo": ["Numérica", "Numérica", "Numérica", "Nominal", "Binaria"],
        "Estrategia": [
            "Mediana", "Mediana", "Mediana", "Moda", "Moda",
        ],
        "Justificacion": [
            "Distribución asimetrica con outliers; la mediana es más robusta que la media.",
            "Distribución aproximadamente simétrica; la mediana conserva el orden del puntaje.",
            "Distribución desconocida; la mediana minimiza el sesgo de imputación.",
            "Variable categórica; se imputa con la ocupacion más frecuente en la cartera.",
            "Variable binaria; se imputa con la categoria más comun para conservar el patron.",
        ],
    })
    st.dataframe(tabla_imputacion, use_container_width=True)

    st.markdown("---")
    st.subheader("4. Codificación de variables categoricas")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Variables nominales — One-Hot Encoding**")
        nominales = [
            "sexo", "estado_civil", "ocupacion", "zona_residencia",
            "region", "tipo_vehiculo", "uso_vehiculo", "metodo_pago", "canal_venta",
        ]
        for v in nominales:
            if v in df.columns:
                st.write(f"- **{v}**: {df[v].nunique()} categorías")
        st.write(
            "Se usa `OneHotEncoder(handle_unknown='ignore')` para manejar "
            "posibles categorías nuevas en el simulador."
        )

    with c2:
        st.markdown("**Variables ordinales — Ordinal Encoding justificado**")
        st.write(
            """
            - **nivel_estudios:** Secundaria (0) < Preparatoria (1) <
              Licenciatura (2) < Posgrado (3)
            - **segmento_marca:** Economico (0) < Medio (1) < Premium (2)

            El orden refleja el costo del vehículo y el perfil del asegurado,
            que se espera correlacionen de forma monótona con la prima y el
            costo esperado.
            """
        )
        st.markdown("**Variables binarias — Codificación directa**")
        st.write(
            "- **tiene_gps, asistencia_vial, mantenimiento_al_dia:** Si = 1, No = 0"
        )

    st.markdown("---")
    st.subheader("5. Escalamiento de variables numéricas")

    vars_demo = ["prima_mensual_mxn", "suma_asegurada_mxn"]
    datos_demo = df[vars_demo].dropna()
    scaler_std = StandardScaler()
    scaler_mm  = MinMaxScaler()
    datos_std  = pd.DataFrame(scaler_std.fit_transform(datos_demo), columns=vars_demo)
    datos_mm   = pd.DataFrame(scaler_mm.fit_transform(datos_demo), columns=vars_demo)

    var_demo = "prima_mensual_mxn"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].hist(datos_demo[var_demo], bins=30, color="#003087", edgecolor="white")
    axes[0].set_title("Original", color="#003087", fontweight="bold")
    axes[0].set_xlabel(var_demo)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].hist(datos_std[var_demo], bins=30, color="#C8102E", edgecolor="white")
    axes[1].set_title("StandardScaler (media=0, std=1)", color="#C8102E", fontweight="bold")
    axes[1].set_xlabel("Valor estandarizado")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    axes[2].hist(datos_mm[var_demo], bins=30, color="#C9A84C", edgecolor="white")
    axes[2].set_title("MinMaxScaler (rango [0, 1])", color="#C9A84C", fontweight="bold")
    axes[2].set_xlabel("Valor normalizado")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.suptitle("Comparación de escalamiento: prima_mensual_mxn",
                 color="#003087", fontweight="bold", fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.write(
        """
        Se utiliza **StandardScaler** como estrategia principal para los modelos
        sensibles a la escala (regresión lineal, Ridge, Lasso, PCA).
        **MinMaxScaler** conviene cuando se requiere que los valores esten en
        un rango definido [0, 1], como en redes neuronales.
        """
    )

    st.markdown(
        """
        <div class="nota-dorada">
        <b>Prevención de fuga de información:</b> El escalador y el imputador
        se ajustan (<code>fit</code>) únicamente con los datos de entrenamiento
        y se aplican (<code>transform</code>) tanto al conjunto de entrenamiento
        como al de prueba. Esto se garantiza mediante el uso de <code>Pipeline</code>
        y <code>ColumnTransformer</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGINA 4: REDUCCION DE DIMENSIONALIDAD
# ============================================================
def pagina_pca(df: pd.DataFrame):
    st.title("Reducción de dimensionalidad — PCA")
    st.write(
        """
        El Análisis de Componentes Principales (PCA) permite proyectar el
        conjunto de datos a un espacio de menor dimension conservando la mayor
        varianza posible. Se aplica con 2 componentes para visualizar las
        pólizas en un plano bidimensional e identificar grupos de riesgo.
        """
    )

    X, y_reg, y_clf, num_cols, nom_cols, ord_cols = preparar_features(df)
    preprocessor = construir_preprocessor(num_cols, nom_cols, ord_cols)

    with st.spinner("Aplicando PCA..."):
        X_transformado = preprocessor.fit_transform(X)
        pca_2 = PCA(n_components=2, random_state=42)
        X_pca = pca_2.fit_transform(X_transformado)
        varianza = pca_2.explained_variance_ratio_

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Varianza explicada — PC1", f"{varianza[0]*100:.2f}%")
    c2.metric("Varianza explicada — PC2", f"{varianza[1]*100:.2f}%")
    c3.metric("Varianza total (PC1 + PC2)", f"{sum(varianza)*100:.2f}%")

    st.markdown("---")
    st.subheader("Pólizas en el plano PCA")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5))
        colores_clf = {0: "#003087", 1: "#C8102E"}
        etiq_clf    = {0: "Normal (0)", 1: "Riesgo alto (1)"}
        for clase in [0, 1]:
            mask = y_clf.values == clase
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=colores_clf[clase], label=etiq_clf[clase],
                       alpha=0.5, s=16, edgecolors="none")
        ax.set_xlabel(f"PC1 ({varianza[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({varianza[1]*100:.1f}%)")
        ax.set_title("PCA coloreado por riesgo_alto",
                     color="#003087", fontweight="bold")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        clase_costo_vals = df["clase_costo"].fillna("Desconocido").values
        colores_costo = {"Bajo": "#003087", "Medio": "#C9A84C", "Alto": "#C8102E"}
        fig, ax = plt.subplots(figsize=(7, 5))
        for clase in ["Bajo", "Medio", "Alto"]:
            mask = clase_costo_vals == clase
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=colores_costo[clase], label=clase,
                       alpha=0.5, s=16, edgecolors="none")
        ax.set_xlabel(f"PC1 ({varianza[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({varianza[1]*100:.1f}%)")
        ax.set_title("PCA coloreado por clase_costo",
                     color="#003087", fontweight="bold")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("Varianza acumulada por número de componentes")

    pca_full = PCA(random_state=42)
    pca_full.fit(X_transformado)
    varianza_acumulada = np.cumsum(pca_full.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(varianza_acumulada) + 1),
            varianza_acumulada * 100, color="#003087", linewidth=2)
    ax.axhline(y=90, color="#C8102E", linestyle="--", linewidth=1.2, label="Umbral 90%")
    ax.axhline(y=95, color="#C9A84C", linestyle="--", linewidth=1.2, label="Umbral 95%")
    ax.set_xlabel("Número de componentes")
    ax.set_ylabel("Varianza acumulada (%)")
    ax.set_title("Varianza acumulada segun número de componentes",
                 color="#003087", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.write(
        f"""
        Con 2 componentes se explica el **{sum(varianza)*100:.1f}%** de la varianza
        total. Los graficos muestran que las pólizas de riesgo alto y costo alto
        se concentran en ciertas regiones del plano PCA, aunque existe superposicion
        considerable. Esto indica que PCA es util para visualización exploratoria,
        pero no reemplaza al modelo predictivo para una separación precisa de grupos.
        """
    )


# ============================================================
# PAGINA 5: MODELADO
# ============================================================
def pagina_modelado(df: pd.DataFrame):
    st.title("Modelado y evaluación")
    st.write(
        """
        Se entrenan y comparan modelos de regresión para predecir el costo esperado
        anual y modelos de clasificación para identificar pólizas de riesgo alto.
        Todos los modelos se construyen dentro de un Pipeline que integra el
        preprocesamiento, garantizando que el escalador e imputador solo se
        ajusten con datos de entrenamiento.
        """
    )

    X, y_reg, y_clf, num_cols, nom_cols, ord_cols = preparar_features(df)

    # ======== REGRESION ========
    st.markdown("---")
    st.subheader("Modelos de regresión — costo_esperado_anual_mxn")
    st.write("Division: 80% entrenamiento / 20% prueba con `random_state=42`.")

    with st.spinner("Entrenando modelos de regresión..."):
        res_reg, pipes_reg, X_tr_r, X_te_r, y_tr_r, y_te_r = entrenar_regresion(
            X, y_reg, num_cols, nom_cols, ord_cols
        )

    df_res_reg = (
        pd.DataFrame(res_reg)
        .T.reset_index()
        .rename(columns={"index": "Modelo"})
    )
    st.dataframe(df_res_reg, use_container_width=True)

    # Gráfica comparación regresión
    metricas_reg = ["MAE", "RMSE", "R2"]
    colores_mod  = ["#003087", "#C8102E", "#C9A84C", "#555555", "#006633"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for i, métrica in enumerate(metricas_reg):
        valores = [res_reg[m][métrica] for m in res_reg]
        axes[i].bar(list(res_reg.keys()), valores,
                    color=colores_mod, edgecolor="white")
        axes[i].set_title(métrica, color="#003087", fontweight="bold")
        axes[i].set_ylabel(métrica)
        axes[i].tick_params(axis="x", rotation=22, labelsize=8)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)
    plt.suptitle("Comparación de modelos de regresión",
                 color="#003087", fontweight="bold", fontsize=13)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    mejor = max(res_reg.items(), key=lambda x: x[1]["R2"])
    st.write(
        f"El modelo con mejor **R2** en prueba es **{mejor[0]}** "
        f"(R2 = {mejor[1]['R2']:.4f}, MAE = ${mejor[1]['MAE']:,.0f} MXN, "
        f"RMSE = ${mejor[1]['RMSE']:,.0f} MXN)."
    )

    st.markdown("---")
    st.subheader("Importancia de variables — Random Forest Regressor")

    pipe_rf_reg = pipes_reg["Random Forest"]
    prep_rf_reg = pipe_rf_reg.named_steps["preprocessor"]
    mod_rf_reg  = pipe_rf_reg.named_steps["modelo"]

    try:
        nombres_num = num_cols
        nombres_nom = list(
            prep_rf_reg.named_transformers_["nom"]
            .named_steps["onehot"]
            .get_feature_names_out(nom_cols)
        )
        nombres_ord = ord_cols
        todos_nombres = nombres_num + nombres_nom + nombres_ord

        imp_reg = mod_rf_reg.feature_importances_
        df_imp_reg = (
            pd.DataFrame({"Variable": todos_nombres, "Importancia": imp_reg})
            .sort_values("Importancia", ascending=False)
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(df_imp_reg["Variable"][::-1],
                df_imp_reg["Importancia"][::-1],
                color="#003087", edgecolor="white")
        ax.set_xlabel("Importancia relativa")
        ax.set_title("Top 15 variables — Random Forest Regressor",
                     color="#003087", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        top5 = df_imp_reg["Variable"].head(5).tolist()
        st.write(
            f"Las cinco variables más relevantes para el costo esperado son: "
            f"**{top5[0]}**, **{top5[1]}**, **{top5[2]}**, **{top5[3]}** y **{top5[4]}**. "
            "El historial de siniestros y la suma asegurada dominan la predicción, "
            "lo que es coherente con los principios actuariales."
        )
    except Exception:
        st.info("No se pudieron extraer los nombres de variables del pipeline.")

    # ======== CLASIFICACION ========
    st.markdown("---")
    st.subheader("Modelos de clasificación — riesgo_alto")
    st.write(
        """
        Se aplica `stratify=y` en el split para mantener la proporción de clases
        y `class_weight='balanced'` para compensar el desbalance (~15% positivos).
        """
    )

    with st.spinner("Entrenando modelos de clasificación..."):
        res_clf, pipes_clf, matrices_conf, X_tr_c, X_te_c, y_tr_c, y_te_c = (
            entrenar_clasificacion(X, y_clf, num_cols, nom_cols, ord_cols)
        )

    df_res_clf = (
        pd.DataFrame(res_clf)
        .T.reset_index()
        .rename(columns={"index": "Modelo"})
    )
    st.dataframe(df_res_clf, use_container_width=True)

    st.markdown(
        """
        <div class="nota-dorada">
        En clasificación con clases desbalanceadas el <b>Recall</b> es la métrica
        crítica: indica que porcentaje de pólizas de riesgo alto fueron identificadas
        correctamente. Un Recall bajo implica que el modelo deja pasar casos de alto
        riesgo sin advertencia. El <b>F1-Score</b> combina Precisión y Recall y es
        la métrica de referencia cuando las clases estan desbalanceadas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Matrices de confusion")
    cols_mc = st.columns(len(matrices_conf))
    for i, (nombre, mc) in enumerate(matrices_conf.items()):
        with cols_mc[i]:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(mc, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Normal", "Alto"],
                        yticklabels=["Normal", "Alto"],
                        ax=ax, linewidths=1, linecolor="white")
            ax.set_xlabel("Predicción")
            ax.set_ylabel("Valor real")
            ax.set_title(f"Matriz de confusion\n{nombre}",
                         color="#003087", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    st.subheader("Importancia de variables — Random Forest Classifier")

    pipe_rf_clf = pipes_clf["Random Forest"]
    prep_rf_clf = pipe_rf_clf.named_steps["preprocessor"]
    mod_rf_clf  = pipe_rf_clf.named_steps["modelo"]

    try:
        nombres_num = num_cols
        nombres_nom = list(
            prep_rf_clf.named_transformers_["nom"]
            .named_steps["onehot"]
            .get_feature_names_out(nom_cols)
        )
        nombres_ord = ord_cols
        todos_nombres = nombres_num + nombres_nom + nombres_ord

        imp_clf = mod_rf_clf.feature_importances_
        df_imp_clf = (
            pd.DataFrame({"Variable": todos_nombres, "Importancia": imp_clf})
            .sort_values("Importancia", ascending=False)
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(df_imp_clf["Variable"][::-1],
                df_imp_clf["Importancia"][::-1],
                color="#C8102E", edgecolor="white")
        ax.set_xlabel("Importancia relativa")
        ax.set_title("Top 15 variables — Random Forest Classifier",
                     color="#C8102E", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    except Exception:
        st.info("No se pudieron extraer los nombres de variables del pipeline de clasificación.")


# ============================================================
# PAGINA 6: SIMULADOR ACTUARIAL
# ============================================================
def pagina_simulador(df: pd.DataFrame):
    st.title("Simulador actuarial")
    st.write(
        """
        Ingrese los datos de una póliza nueva para estimar su costo esperado
        anual y determinar si pertenece al grupo de riesgo alto. Los modelos
        son los Random Forest entrenados en la seccion de modelado.
        """
    )

    X, y_reg, y_clf, num_cols, nom_cols, ord_cols = preparar_features(df)

    with st.spinner("Cargando modelos..."):
        _, pipes_reg, *_ = entrenar_regresion(X, y_reg, num_cols, nom_cols, ord_cols)
        _, pipes_clf, *_ = entrenar_clasificacion(X, y_clf, num_cols, nom_cols, ord_cols)

    pipe_reg = pipes_reg["Random Forest"]
    pipe_clf = pipes_clf["Random Forest"]

    st.markdown("---")
    st.subheader("Datos del conductor")
    c1, c2, c3 = st.columns(3)

    with c1:
        edad_conductor        = st.number_input("Edad del conductor", 18, 85, 35)
        sexo                  = st.selectbox("Sexo", ["Masculino", "Femenino", "No especificado"])
        estado_civil          = st.selectbox("Estado civil", ["Soltero", "Casado", "Divorciado", "Viudo"])
        nivel_estudios        = st.selectbox("Nivel de estudios", ORDEN_NIVEL_ESTUDIOS)
    with c2:
        ocupacion             = st.selectbox("Ocupacion",
                                             ["Empleado", "Independiente", "Estudiante",
                                              "Empresario", "Profesor", "Otro"])
        ingreso_mensual_mxn   = st.number_input("Ingreso mensual (MXN)", 0.0, 200000.0, 20000.0, 500.0)
        score_crediticio      = st.number_input("Score crediticio", 300.0, 850.0, 650.0, 1.0)
        zona_residencia       = st.selectbox("Zona de residencia", ["Urbana", "Suburbana", "Rural"])
    with c3:
        region                = st.selectbox("Region", ["Centro", "Norte", "Sur", "Occidente", "Bajio"])
        antiguedad_cliente    = st.number_input("Antigüedad como cliente (años)", 0.0, 30.0, 3.0, 0.5)
        tiene_gps             = st.selectbox("Tiene GPS", ["Si", "No"])
        asistencia_vial       = st.selectbox("Asistencia vial", ["Si", "No"])

    st.subheader("Datos del vehículo y la póliza")
    c4, c5, c6 = st.columns(3)

    with c4:
        tipo_vehiculo         = st.selectbox("Tipo de vehículo",
                                             ["Sedan", "Compacto", "SUV", "Pickup", "Deportivo"])
        edad_vehiculo         = st.number_input("Edad del vehículo (años)", 0.0, 25.0, 5.0, 0.5)
        km_anuales            = st.number_input("Kilómetros anuales", 0.0, 80000.0, 15000.0, 500.0)
        uso_vehiculo          = st.selectbox("Uso del vehículo",
                                             ["Particular", "Trabajo", "Taxi/Plataforma"])
    with c5:
        segmento_marca        = st.selectbox("Segmento de marca", ORDEN_SEGMENTO_MARCA)
        suma_asegurada        = st.number_input("Suma asegurada (MXN)", 50000.0, 2000000.0, 300000.0, 10000.0)
        prima_mensual         = st.number_input("Prima mensual (MXN)", 0.0, 5000.0, 600.0, 50.0)
        deducible_pct         = st.selectbox("Deducible (%)", [3, 5, 10, 15, 20])
    with c6:
        metodo_pago           = st.selectbox("Metodo de pago", ["Mensual", "Trimestral", "Anual"])
        canal_venta           = st.selectbox("Canal de venta", ["Agente", "Online", "Banco", "Broker"])
        mantenimiento         = st.selectbox("Mantenimiento al dia", ["Si", "No"])
        historial_3a          = st.number_input("Siniestros en 3 años", 0, 10, 0)
        siniestros_12m        = st.number_input("Siniestros en 12 meses", 0, 5, 0)
        dias_renovacion       = st.number_input("Dias hasta renovacion", 0, 365, 180)
        puntaje_zona          = st.number_input("Puntaje riesgo de zona (0-100)", 0.0, 100.0, 60.0, 0.5)

    st.markdown("---")

    if st.button("Generar predicción actuarial"):
        log_ingreso          = np.log1p(ingreso_mensual_mxn)
        km_por_anio_vehiculo = km_anuales / (edad_vehiculo + 1)
        tiene_gps_bin        = 1 if tiene_gps == "Si" else 0
        asistencia_bin       = 1 if asistencia_vial == "Si" else 0
        mantenimiento_bin    = 1 if mantenimiento == "Si" else 0

        nuevo = pd.DataFrame([{
            "edad_conductor":              edad_conductor,
            "sexo":                        sexo,
            "estado_civil":                estado_civil,
            "nivel_estudios":              nivel_estudios,
            "ocupacion":                   ocupacion,
            "zona_residencia":             zona_residencia,
            "region":                      region,
            "antiguedad_cliente_anios":    antiguedad_cliente,
            "log_ingreso":                 log_ingreso,
            "score_crediticio":            score_crediticio,
            "prima_mensual_mxn":           prima_mensual,
            "suma_asegurada_mxn":          suma_asegurada,
            "deducible_pct":               deducible_pct,
            "historial_siniestros_3_anios": historial_3a,
            "km_anuales":                  km_anuales,
            "edad_vehiculo_anios":         edad_vehiculo,
            "tipo_vehiculo":               tipo_vehiculo,
            "uso_vehiculo":                uso_vehiculo,
            "segmento_marca":              segmento_marca,
            "metodo_pago":                 metodo_pago,
            "canal_venta":                 canal_venta,
            "tiene_gps":                   tiene_gps_bin,
            "asistencia_vial":             asistencia_bin,
            "mantenimiento_al_dia":        mantenimiento_bin,
            "dias_hasta_renovacion":       dias_renovacion,
            "puntaje_riesgo_zona":         puntaje_zona,
            "numero_siniestros_12m":       siniestros_12m,
            "km_por_anio_vehiculo":        km_por_anio_vehiculo,
        }])

        costo_pred  = pipe_reg.predict(nuevo)[0]
        riesgo_pred = pipe_clf.predict(nuevo)[0]
        prob_riesgo = pipe_clf.predict_proba(nuevo)[0][1]

        st.subheader("Resultado de la predicción")
        cr1, cr2, cr3 = st.columns(3)

        with cr1:
            st.markdown(
                f"""
                <div class="tarjeta">
                    <div class="etiqueta">Costo esperado anual estimado</div>
                    <div class="valor">$ {costo_pred:,.0f} MXN</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cr2:
            clase_css   = "tarjeta-riesgo-alto" if riesgo_pred == 1 else "tarjeta-riesgo-normal"
            etiq_riesgo = "RIESGO ALTO" if riesgo_pred == 1 else "RIESGO NORMAL"
            st.markdown(
                f"""
                <div class="{clase_css}">
                    <div class="etiqueta">Clasificación de riesgo</div>
                    <div class="valor">{etiq_riesgo}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cr3:
            st.markdown(
                f"""
                <div class="tarjeta">
                    <div class="etiqueta">Probabilidad de riesgo alto</div>
                    <div class="valor">{prob_riesgo*100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        recomendación = (
            "Se recomienda revisar la tarificación y considerar medidas de mitigacion de riesgo."
            if riesgo_pred == 1
            else "La póliza presenta un perfil de riesgo dentro del rango normal de la cartera."
        )
        st.markdown(
            f"""
            <div class="nota-dorada">
            <b>Interpretación actuarial:</b> El modelo estima un costo esperado de
            <b>${costo_pred:,.0f} MXN</b> al año. La probabilidad de pertenecer al
            grupo de riesgo alto es del <b>{prob_riesgo*100:.1f}%</b>. {recomendación}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="nota-roja">
            <b>Nota metodologica:</b> Esta predicción proviene de modelos entrenados
            con datos sinteticos con fines académicos. No debe utilizarse para
            decisiones reales de tarificación sin validación con datos de campo y
            revisión actuarial especializada.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# PAGINA 7: IMAGENES
# ============================================================
def pagina_imagenes():
    st.title("Procesamiento básico de imágenes")
    st.write(
        """
        En el contexto de seguros de automóvil, las imágenes documentan el estado
        del vehículo, evidencias de siniestros y condiciones al momento de la
        contratación. Esta seccion demuestra el manejo de imágenes con Python y
        Streamlit aplicando transformaciones básicas.
        """
    )

    st.markdown("---")
    imagen_cargada = st.file_uploader(
        "Cargar imagen de vehículo o evidencia de siniestro",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if imagen_cargada is None:
        st.markdown(
            """
            <div class="nota-dorada">
            No se ha cargado ninguna imagen. Utilice el selector de archivos para
            cargar una imagen en formato JPG, PNG, BMP o WEBP.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    imagen_pil = Image.open(imagen_cargada).convert("RGB")
    ancho_orig, alto_orig = imagen_pil.size

    st.markdown("---")
    st.subheader("Imagen original")
    st.image(imagen_pil,
             caption=f"Imagen original — {ancho_orig} x {alto_orig} píxeles",
             use_container_width=True)

    st.markdown("---")
    st.subheader("Transformaciones aplicadas")
    st.write(
        """
        Se muestran cinco transformaciones básicas que podrian aplicarse en un
        flujo de inspección previa a la revisión manual o al envío a un modelo
        de vision por computadora.
        """
    )

    # 1. Resize
    nuevo_ancho  = 400
    nuevo_alto   = int(alto_orig * nuevo_ancho / ancho_orig)
    img_resize   = imagen_pil.resize((nuevo_ancho, nuevo_alto))

    # 2. Crop (recorte central del 66%)
    mw           = ancho_orig // 6
    mh           = alto_orig  // 6
    img_crop     = imagen_pil.crop((mw, mh, ancho_orig - mw, alto_orig - mh))

    # 3. Blur (desenfoque gaussiano)
    img_blur     = imagen_pil.filter(ImageFilter.GaussianBlur(radius=4))

    # 4. Sharpening (realce de nitidez)
    img_sharp    = ImageEnhance.Sharpness(imagen_pil).enhance(3.0)

    # 5. Contraste aumentado
    img_contrast = ImageEnhance.Contrast(imagen_pil).enhance(2.0)

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    c5, _  = st.columns(2)

    c1.image(img_resize,   caption=f"Resize — {nuevo_ancho} x {nuevo_alto} px", use_container_width=True)
    c2.image(img_crop,     caption="Crop — recorte del 66% central", use_container_width=True)
    c3.image(img_blur,     caption="Blur — desenfoque gaussiano (radio = 4)", use_container_width=True)
    c4.image(img_sharp,    caption="Sharpening — realce de nitidez (factor = 3.0)", use_container_width=True)
    c5.image(img_contrast, caption="Contraste aumentado (factor = 2.0)", use_container_width=True)

    st.markdown("---")
    st.subheader("Histograma de canales de color (RGB)")
    st.write(
        """
        El histograma de color muestra la distribución de intensidades en los
        canales Rojo, Verde y Azul. En el contexto de seguros, imágenes con
        alta concentración en tonos oscuros pueden indicar baja iluminación,
        reduciendo la calidad del registro de evidencia.
        """
    )

    img_arr = np.array(imagen_pil)
    fig, ax = plt.subplots(figsize=(10, 4))
    config_canales = [
        (0, "#C8102E", "Canal Rojo"),
        (1, "#006633", "Canal Verde"),
        (2, "#003087", "Canal Azul"),
    ]
    for idx, color_c, label_c in config_canales:
        canal = img_arr[:, :, idx].flatten()
        hist_vals, bin_edges = np.histogram(canal, bins=256, range=(0, 256))
        ax.plot(bin_edges[:-1], hist_vals, color=color_c,
                alpha=0.8, label=label_c, linewidth=1.5)
    ax.set_xlabel("Intensidad de pixel (0 - 255)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Histograma de canales de color",
                 color="#003087", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Aislamiento de canal de color")
    canal_sel = st.selectbox("Canal a visualizar", ["Rojo", "Verde", "Azul"])
    canal_idx = {"Rojo": 0, "Verde": 1, "Azul": 2}[canal_sel]

    img_canal = np.zeros_like(img_arr)
    img_canal[:, :, canal_idx] = img_arr[:, :, canal_idx]
    st.image(img_canal.astype(np.uint8),
             caption=f"Canal {canal_sel} aislado",
             use_container_width=True)


# ============================================================
# PAGINA 8: CONCLUSIONES
# ============================================================
def pagina_conclusiones():
    st.title("Conclusiones y consideraciones finales")

    st.markdown("---")
    st.subheader("Hallazgos principales")
    st.write(
        """
        **Exploración de datos:** La variable `riesgo_alto` presenta un desbalance
        marcado (~15% positivos), caracteristico de carteras de seguros reales.
        Las variables con mayor correlación con el costo esperado son
        `numero_siniestros_12m` y `historial_siniestros_3_anios`, confirmando el
        principio actuarial de que el historial de siniestralidad es el mejor
        predictor del riesgo futuro.

        **Preprocesamiento:** La variable nueva `km_por_anio_vehiculo` enriqueció el
        conjunto de predictores al capturar la intensidad de uso del vehículo. La
        transformación logaritmica del ingreso mejoro la simetria de la distribución
        y el comportamiento de los modelos lineales.

        **Modelado:** El Random Forest supero consistentemente a los modelos lineales
        en R2, MAE y RMSE, lo que indica relaciones no lineales entre las variables
        predictoras y el costo esperado. Para clasificación, el uso de
        `class_weight='balanced'` mejoro significativamente el Recall sobre la clase
        positiva frente a modelos sin ajuste de peso.

        **Reducción de dimensionalidad:** PCA con 2 componentes explica una fraccion
        limitada de la varianza total, lo que refleja la alta dimensionalidad efectiva
        de los datos. Los grupos de riesgo alto no son perfectamente separables en el
        plano PCA, por lo que esta técnica es util para visualización pero no como
        herramienta predictiva en este contexto.
        """
    )

    st.markdown("---")
    st.subheader("Limitaciones del proyecto")
    st.write(
        """
        - La base de datos es sintética. Los patrones y correlaciones pueden no
          reflejar fielmente la realidad de una cartera de seguros en Mexico.
        - No se implemento validación cruzada (k-fold cross-validation) para estimar
          el error de generalización de forma más robusta.
        - Los modelos de ensamble como Random Forest no son interpretables de forma
          directa. En aplicaciones reales, la regulacion puede exigir modelos
          explicables.
        - El simulador presenta predicciones puntuales sin intervalos de confianza.
          En la práctica actuarial, la incertidumbre de la estimación es tan
          importante como el valor puntual.
        """
    )

    st.markdown("---")
    st.subheader("Consideraciones éticas")
    st.markdown(
        """
        <div class="nota-roja">
        <b>Uso responsable de modelos en seguros:</b><br><br>
        El uso de machine learning en tarificación plantea preguntas éticas
        que deben abordarse antes de cualquier implementación real:
        <ul>
            <li><b>Variables sensibles:</b> Variables como <code>sexo</code>,
            <code>zona_residencia</code> o <code>region</code> pueden introducir
            discriminacion si no se manejan con cuidado, ya que correlacionan con
            factores socioeconomicos protegidos por ley.</li>
            <li><b>Equidad en tarificación:</b> Un modelo que asigne primas muy
            altas a grupos demográficos especificos puede ser considerado
            discriminatorio, incluso si es estadísticamente correcto.</li>
            <li><b>Transparencia:</b> Los asegurados tienen derecho a conocer las
            razones por las que se les asigna una prima o categoria de riesgo.
            Los modelos de caja negra dificultan este proceso.</li>
            <li><b>Validación con datos reales:</b> Ningun modelo entrenado con
            datos sinteticos debe usarse en producción sin validación exhaustiva
            con datos de campo y revisión de especialistas actuariales.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("Recomendaciones y posibles mejoras")
    st.write(
        """
        1. **Validación cruzada:** Implementar k-fold cross-validation para
           estimaciones más confiables del error de generalización.
        2. **Ajuste de hiperparametros:** Usar `GridSearchCV` o `RandomizedSearchCV`
           para optimizar automaticamente los parametros del Random Forest y
           Gradient Boosting.
        3. **Modelos avanzados:** Explorar `GradientBoostingClassifier`, XGBoost
           o LightGBM, que suelen superar al Random Forest en datos tabulares.
        4. **Intervalos de predicción:** Para el costo esperado, implementar
           regresión cuantílica para reportar rangos de incertidumbre.
        5. **Explicabilidad:** Integrar SHAP (SHapley Additive exPlanations)
           para explicar las predicciones individuales en el simulador.
        6. **Monitoreo en producción:** Establecer un protocolo para detectar
           deriva del modelo (model drift) cuando cambie la distribución de
           los datos en producción.
        """
    )

    st.markdown("---")
    st.markdown(
        """
        <div class="bloque-institucional">
            <h2>Universidad Michoacana de San Nicolás de Hidalgo</h2>
            <p>Proyecto Integrador — Actuaría y Ciencia de Datos — 8vo Semestre</p>
            <p>Sistema actuarial de predicción de riesgo y costo esperado en seguros de automóvil</p>
            <p><b>Alumnas:</b> Solanje Aide Salgado Méndez &nbsp;|&nbsp; Darina Calderón Rivera</p>
            <p><b>Profesor:</b> Dr. José Alberto Guzmán Torres</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FUNCION PRINCIPAL
# ============================================================
def main():
    seccion = renderizar_sidebar()

    if seccion == "Inicio":
        pagina_inicio()
        return

    # Las demas secciones requieren la base de datos
    if not os.path.exists(RUTA_DATOS):
        st.error(f"No se encontro el archivo de datos en: {RUTA_DATOS}")
        st.info(
            "Asegurese de colocar el archivo CSV dentro de la carpeta "
            "'data/' del proyecto con el nombre 'seguro_auto_actuarial.csv'."
        )
        return

    df = cargar_datos(RUTA_DATOS)

    if seccion == "Exploración de datos":
        pagina_exploracion(df)
    elif seccion == "Preprocesamiento":
        pagina_preprocesamiento(df)
    elif seccion == "Reducción de dimensionalidad":
        pagina_pca(df)
    elif seccion == "Modelado":
        pagina_modelado(df)
    elif seccion == "Simulador actuarial":
        pagina_simulador(df)
    elif seccion == "Imágenes":
        pagina_imagenes()
    elif seccion == "Conclusiones":
        pagina_conclusiones()


if __name__ == "__main__":
    main()
