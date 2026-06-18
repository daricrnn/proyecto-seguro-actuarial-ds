# ============================================================================
# utils/plots.py
# Funciones de visualización reutilizables
# Sistema Actuarial de Predicción de Riesgo — UMSNH
# Paleta institucional:
#   Azul Oscuro : #003087
#   Rojo/Guinda : #C8102E
#   Dorado      : #C9A84C
# ============================================================================

# Importamos librerías 
import numpy as np 
import pandas as pd  
import seaborn as sns 

# Constantes de color institucional de la UMSNH en formato Hexadecimal para pintar las gráficas
AZUL = "#003087" 
ROJO = "#C8102E" 
DORADO = "#C9A84C"  


def histogramas_numericas(df: pd.DataFrame, variables: list, filas: int = 2, cols: int = 4):
    """
    Genera una cuadricula de histogramas para las variables numericas indicadas.
    """
    # Crea un lienzo con una cuadrícula de subgráficas (especificando filas, columnas y el tamaño total de la imagen)
    fig, axes = plt.subplots(filas, cols, figsize=(cols * 4, filas * 3.5))
    
    # Aplana la matriz de subgráficas en una sola lista unidimensional para poder recorrerla fácilmente con un bucle
    axes = axes.flatten()
    
    # Inicia un ciclo para recorrer las variables y sus posiciones correspondientes en la cuadrícula de gráficas
    for i, var in enumerate(variables[:filas * cols]):
        # Verifica si la variable realmente existe dentro de las columnas del DataFrame para evitar que el programa truene
        if var in df.columns:
            # Dibuja el histograma eliminando los datos vacíos, usando 30 barras, color azul, borde blanco y 90% de opacidad
            axes[i].hist(df[var].dropna(), bins=30,
                         color=AZUL, edgecolor="white", alpha=0.9)
            # Coloca el nombre de la variable como título de la subgráfica actual en letra negrita, tamaño 9 y color azul
            axes[i].set_title(var, fontsize=9, color=AZUL, fontweight="bold")
            # Coloca la etiqueta "Frecuencia" en el eje vertical (Y) de la subgráfica
            axes[i].set_ylabel("Frecuencia", fontsize=8)
            # Quita la línea del borde superior de la subgráfica actual para que se vea más limpio (estilo minimalista)
            axes[i].spines["top"].set_visible(False)
            # Quita la línea del borde derecho de la subgráfica actual
            axes[i].spines["right"].set_visible(False)
            
    # Inicia otro ciclo para borrar o apagar los cuadros de las gráficas que hayan quedado vacíos (si metiste menos variables que espacios)
    for j in range(len(variables), len(axes)):
     # Oculta por completo la subgráfica sobrante para que no aparezca un cuadro blanco feo y vacío
        axes[j].set_visible(False)
        
     # Coloca un gran título general centrado en la parte superior de todo el conjunto de histogramas
    plt.suptitle("Histogramas de variables numericas",
                 fontsize=13, color=AZUL, fontweight="bold")
     # Ajusta automáticamente los márgenes y espacios entre gráficas para que ningún texto se encime o se corte
    plt.tight_layout()
    # Devuelve el objeto de la figura completa para que pueda ser mostrado o guardado en la libreta principal
    return fig


def boxplots_outliers(df: pd.DataFrame, variables: list):
    """
    Genera boxplots para detectar outliers en las variables indicadas.
    """
    # Cuenta cuántas variables se enviaron para graficar y lo guarda en la variable 'n'
    n = len(variables)
    # Crea un lienzo con 1 fila y 'n' columnas (una columna para el diagrama de cada variable)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.5, 5))
    
    # Si solo se envió 1 variable, convierte el eje en una lista para que el ciclo 'for' no marque error de lectura
    if n == 1:
        axes = [axes]
        
    # Inicia un ciclo para recorrer cada variable y dibujar su diagrama de caja correspondiente
    for i, var in enumerate(variables):
         # Valida que la columna exista dentro de la base de datos antes de proceder
        if var in df.columns:
             # Dibuja el diagrama de caja y bigotes controlando detalladamente la estética de cada una de sus partes
            axes[i].boxplot(
                df[var].dropna(), patch_artist=True,  # # patch_artist=True activa el poder rellenar la caja con color personalizado
                boxprops=dict(facecolor=AZUL, color=AZUL),  # # Pinta el cuerpo de la caja y sus bordes de color Azul
                medianprops=dict(color=DORADO, linewidth=2),  # # Pinta la línea de la mediana de color Dorado y doble grosor
                whiskerprops=dict(color=AZUL),  # # Pinta las líneas de los bigotes de color Azul
                capprops=dict(color=AZUL),  # # Pinta las tapas de los extremos de los bigotes de color Azul
                flierprops=dict(marker="o", color=ROJO, alpha=0.45, markersize=4),  # # Pinta los valores atípicos (outliers) como bolitas rojas semi-transparentes
            )
            # Configura el título de la gráfica actual con el nombre de la variable en azul y negrita
            axes[i].set_title(var, fontsize=9, color=AZUL, fontweight="bold")
            # Coloca la palabra "Valor" en el eje vertical (Y)
            axes[i].set_ylabel("Valor", fontsize=8)
            # Remueve la línea del borde superior de la gráfica
            axes[i].spines["top"].set_visible(False)
           # Remueve la línea del borde derecho de la gráfica
            axes[i].spines["right"].set_visible(False)
            
    # Añade el súper título general centrado arriba de todos los diagramas de caja
    plt.suptitle("Boxplots — identificacion de outliers",
                 fontsize=13, color=AZUL, fontweight="bold")
    # Acomoda los espacios internos para que el diseño luzca perfectamente distribuido
    plt.tight_layout()
    # Regresa la figura terminada
    return fig


def matriz_correlacion(df: pd.DataFrame, variables: list):
    """
    Genera un heatmap de correlacion de Pearson (triangulo inferior).
    """
    # Calcula la matriz de coeficientes de correlación de Pearson únicamente entre las variables numéricas seleccionadas
    mat = df[variables].corr(method="pearson", numeric_only=True)
    # Crea una máscara booleana con la forma del triángulo superior para poder ocultar esa mitad (ya que es un espejo repetido)
    mask = np.triu(np.ones_like(mat, dtype=bool))
    # Prepara el lienzo con una gráfica individual de tamaño 12x9 pulgadas
    fig, ax = plt.subplots(figsize=(12, 9))
    
    # Dibuja el mapa de calor (Heatmap) inyectando la matriz, la máscara para borrar la mitad de arriba y activando los números adentro
    sns.heatmap(mat, mask=mask, annot=True, fmt=".2f",
                cmap="Blues", ax=ax, linewidths=0.5,  # # Usa la paleta de Azules y pone líneas delgadas separadoras de 0.5 entre cuadros
                linecolor="#DDDDDD", annot_kws={"size": 9})  # # Define que las líneas de división sean gris claro y la letra de los números tamaño 9
                
    # Establece el título de la matriz de correlación con su formato institucional y un espaciado (pad) de 14 para que no choque
    ax.set_title("Matriz de correlacion de Pearson",
                 fontsize=13, color=AZUL, fontweight="bold", pad=14)
    # Limpia y reajusta los márgenes del mapa de calor
    plt.tight_layout()
    # Regresa la figura de la matriz lista para desplegar
    return fig


def balance_clases(serie: pd.Series, etiquetas: list = None):
    """
    Grafica de barras con el balance de una variable binaria.
    """
    # Cuenta cuántos registros pertenecen al '0' y cuántos al '1', ordenando los resultados por su índice
    conteo = serie.value_counts().sort_index()
    # Si el usuario no especificó nombres para las etiquetas, convierte los números de los índices (0, 1) en texto por defecto
    if etiquetas is None:
        etiquetas = [str(i) for i in conteo.index]
    # Calcula el promedio de la serie (que en variables de 0 y 1 equivale al porcentaje de casos positivos) y lo multiplica por 100
    pct = serie.mean() * 100
    # Prepara una ventana gráfica pequeña de 5x4 pulgadas
    fig, ax = plt.subplots(figsize=(5, 4))
    
    # Dibuja la gráfica de barras verticales asignando el Azul a la primera barra (Normal) y el Rojo a la segunda (Riesgo Alto)
    barras = ax.bar(etiquetas, conteo.values,
                    color=[AZUL, ROJO], edgecolor="white", linewidth=1.2)
                    
    # Coloca el título de la gráfica indicando dinámicamente el porcentaje exacto de asegurados con riesgo alto
    ax.set_title(f"Balance de clases ({pct:.1f}% positivos)",
                 color=AZUL, fontweight="bold")
    # Pone la etiqueta descriptiva en el eje vertical
    ax.set_ylabel("Numero de registros")
    # Elimina el borde superior de la gráfica
    ax.spines["top"].set_visible(False)
    # Elimina el borde derecho de la gráfica
    ax.spines["right"].set_visible(False)
    
    # Inicia un ciclo para escribir el número exacto de clientes arriba de cada barra correspondiente
    for b in barras:
        # Obtiene la altura actual de la barra (la cantidad de registros en esa categoría)
        h = b.get_height()
        # Coloca el texto con el número centrado exactamente encima del tope de la barra con un desfase de +4 para que flote
        ax.text(b.get_x() + b.get_width() / 2, h + 4,
                str(h), ha="center", va="bottom", fontsize=11)
                
    # Corrige los márgenes de la imagen
    plt.tight_layout()
    # # Regresa la gráfica de balance de frecuencias
    return fig


def grafica_pca(X_pca, etiquetas, colores_dict: dict, titulo: str, varianza: list):
    """
    Scatter plot de los datos proyectados en el plano PCA.
    """
    # Diseña un lienzo de 7x5 pulgadas para proyectar el plano bidimensional de PCA
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Bucle que recorre el diccionario para graficar cada clase (Normal / Alto) con su color asignado
    for clase, color in colores_dict.items():
        # # Crea un filtro lógico (máscara) que identifica cuáles registros pertenecen a la clase que se está evaluando en el turno
        mask = np.array(etiquetas) == clase
        # Dibuja los puntos en el mapa usando la columna 0 como eje X (PC1) y la columna 1 como eje Y (PC2)
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, label=str(clase), alpha=0.5, s=16, edgecolors="none")  # # Puntos con 50% de opacidad, tamaño 16 y sin bordes
                   
    # Nombra el eje X agregando dinámicamente el porcentaje de varianza que logró rescatar el Componente Principal 1
    ax.set_xlabel(f"PC1 ({varianza[0]*100:.1f}%)")
    # Nombra el eje Y agregando el porcentaje de varianza rescatado por el Componente Principal 2
    ax.set_ylabel(f"PC2 ({varianza[1]*100:.1f}%)")
    # Añade el título personalizado en la parte superior en letras azules y negritas
    ax.set_title(titulo, color=AZUL, fontweight="bold")
    # Muestra la caja de leyendas (el cuadro explicativo de qué significa el punto azul y el punto rojo) en tamaño 9
    ax.legend(fontsize=9)
    # Borra la línea de arriba del marco
    ax.spines["top"].set_visible(False)
    # Borra la línea de la derecha del marco
    ax.spines["right"].set_visible(False)
    # Limpia los espacios exteriores del gráfico
    plt.tight_layout()
    # Regresa el scatter plot de PCA finalizado
    return fig


def comparacion_metricas_regresion(resultados: dict):
    """
    Tres barras (MAE, RMSE, R2) comparando los modelos de regresion.
    """
    # Define la paleta fija de 5 colores para los 5 algoritmos del torneo (Azul, Rojo, Dorado, Gris y Verde)
    colores = [AZUL, ROJO, DORADO, "#555555", "#006633"]
    # # Inicializa una ventana que contiene tres subgráficas en una sola fila para evaluar el rendimiento
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    # Ciclo principal que genera las barras para MAE (posición 0), RMSE (posición 1) y R2 (posición 2)
    for i, metrica in enumerate(["MAE", "RMSE", "R2"]):
        # Extrae ordenadamente el valor numérico de la métrica en turno para cada uno de los modelos que compitieron
        valores = [resultados[m][metrica] for m in resultados]
        # Crea el gráfico de barras en la subgráfica actual usando los nombres de los modelos en el eje X y sus errores/ajuste en el eje Y
        axes[i].bar(list(resultados.keys()), valores,
                    color=colores[:len(resultados)], edgecolor="white")  # # Recorta la lista de colores al número exacto de modelos evaluados
        # Pone el nombre de la métrica como título de ese bloque gráfico en azul y negrita
        axes[i].set_title(metrica, color=AZUL, fontweight="bold")
        # Coloca el nombre de la métrica como etiqueta del eje vertical
        axes[i].set_ylabel(metrica)
        # Rota las etiquetas del eje X (los nombres de los modelos) 20 grados e inclina las letras a tamaño 8 para que no se encima el texto
        axes[i].tick_params(axis="x", rotation=20, labelsize=8)
        # Remueve el marco superior de la subgráfica
        axes[i].spines["top"].set_visible(False)
        # Remueve el marco derecho de la subgráfica
        axes[i].spines["right"].set_visible(False)
        
    # Corona todo el conjunto visual con un gran título unificado centrado hasta arriba
    plt.suptitle("Comparacion de modelos de regresion",
                 color=AZUL, fontweight="bold", fontsize=13)
    # Organiza los espacios y márgenes para un acabado profesional
    plt.tight_layout()
    # Regresa las tres gráficas comparativas listas
    return fig


def importancia_variables(nombres: list, importancias, top_n: int = 15,
                           titulo: str = "Importancia de variables", color: str = AZUL):
    """
    Grafica horizontal de importancia de variables del Random Forest.
    """
    # Crea un DataFrame temporal juntando los nombres reales de las variables con sus pesos de importancia calculados
    df_imp = (
        pd.DataFrame({"Variable": nombres, "Importancia": importancias})
        .sort_values("Importancia", ascending=False)  # # Ordena el listado de mayor importancia a menor importancia
        .head(top_n)  # # Corta la tabla y se queda únicamente con el Top (por defecto las 15 más influyentes)
    )
    # Prepara un lienzo para una sola gráfica de 9x5 pulgadas
    fig, ax = plt.subplots(figsize=(9, 5))
    
     # Dibuja las barras de forma horizontal. El truco del [::-1] invierte el orden para que la variable ganadora aparezca hasta arriba
    ax.barh(df_imp["Variable"][::-1], df_imp["Importancia"][::-1],
            color=color, edgecolor="white")
            
    # Coloca el nombre descriptivo abajo en el eje horizontal
    ax.set_xlabel("Importancia relativa")
    # # Añade el título a la gráfica con la configuración de color e intensidad seleccionada
    ax.set_title(titulo, color=color, fontweight="bold")
    # Elimina la línea superior del marco visual
    ax.spines["top"].set_visible(False)
    # Elimina la línea derecha del marco visual
    ax.spines["right"].set_visible(False)
    # Ajusta los márgenes para que los nombres largos de las variables no se queden recortados a la izquierda
    plt.tight_layout()
    # Regresa el diagrama de importancia de variables
    return fig


def matriz_confusion_heatmap(mc, nombre: str):
    """
    Heatmap de una matriz de confusion 2x2.
    """
    # Diseña un lienzo individual compacto de 5x4 pulgadas para contener el cuadro de clasificación
    fig, ax = plt.subplots(figsize=(5, 4))
    
    # Dibuja la cuadrícula de la matriz de confusión pintando los números reales adentro en formato entero (fmt="d")
    sns.heatmap(mc, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Alto"],  # # Nombra las columnas horizontales como la predicción del modelo
                yticklabels=["Normal", "Alto"],  # # Nombra las filas verticales como el valor verdadero real del cliente
                ax=ax, linewidths=1, linecolor="white")  # # Pone bordes blancos limpios de 1 pixel para separar los 4 cuadrantes
                
    # Añade la leyenda del eje X indicando que esas son las respuestas del sistema
    ax.set_xlabel("Prediccion")
    # Añade la leyenda del eje Y indicando que esa es la realidad del conductor
    ax.set_ylabel("Valor real")
    # Coloca el título de la matriz indicando de qué algoritmo estamos revisando los aciertos y errores
    ax.set_title(f"Matriz de confusion — {nombre}",
                 color=AZUL, fontweight="bold")
    # Centra e integra los componentes de la imagen final
    plt.tight_layout()
    # Regresa la matriz de confusión en formato de mapa de calor listo
    return fig