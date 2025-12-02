# ============================================================================
# FITTING.PY - Módulo de Ajuste de Datos Experimentales
# ============================================================================
# Este módulo contiene funciones para ajustar la constante k a partir de
# datos experimentales de temperatura vs tiempo.
#
# El ajuste se basa en la linealización de la Ley de Newton:
#   T(t) = Tm + (T0 - Tm) * e^(-kt)
#   
# Restando Tm y tomando logaritmo:
#   ln(T - Tm) = ln(T0 - Tm) - k*t
#   
# Esto tiene la forma y = b + m*t donde:
#   - y = ln(T - Tm)
#   - b = ln(T0 - Tm)
#   - m = -k (pendiente)
# ============================================================================

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from typing import Tuple, Dict, List
import warnings


def preparar_datos_logaritmicos(tiempos: np.ndarray, 
                                  temperaturas: np.ndarray, 
                                  Tm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepara los datos para el ajuste lineal calculando ln(T - Tm).
    
    La transformación logarítmica linealiza la ecuación exponencial:
    T(t) = Tm + (T0 - Tm) * e^(-kt)  →  ln(T - Tm) = ln(T0 - Tm) - k*t
    
    Parámetros:
    -----------
    tiempos : np.ndarray
        Array de tiempos de medición
    temperaturas : np.ndarray
        Array de temperaturas medidas
    Tm : float
        Temperatura ambiente (debe conocerse o estimarse)
    
    Retorna:
    --------
    Tuple con:
        - tiempos_validos: Tiempos donde T > Tm (datos válidos)
        - delta_T: Diferencias T - Tm
        - ln_delta_T: Logaritmo natural de las diferencias
    
    Nota:
    -----
    Se filtran los puntos donde T <= Tm porque ln(T - Tm) no está
    definido para valores <= 0.
    """
    # Calculamos la diferencia con la temperatura ambiente
    delta_T = temperaturas - Tm
    
    # Filtramos valores donde delta_T > 0 (necesario para el logaritmo)
    # Esto elimina puntos donde la temperatura ya alcanzó el ambiente
    mascara_validos = delta_T > 0
    
    if not np.any(mascara_validos):
        raise ValueError("No hay datos válidos. Todas las temperaturas son <= Tm. "
                        "Verifica el valor de la temperatura ambiente.")
    
    tiempos_validos = tiempos[mascara_validos]
    delta_T_validos = delta_T[mascara_validos]
    
    # Calculamos el logaritmo natural
    ln_delta_T = np.log(delta_T_validos)
    
    # Advertimos si se filtraron muchos puntos
    n_filtrados = len(tiempos) - len(tiempos_validos)
    if n_filtrados > 0:
        warnings.warn(f"Se filtraron {n_filtrados} puntos donde T <= Tm")
    
    return tiempos_validos, delta_T_validos, ln_delta_T


def ajustar_k_regresion_lineal(tiempos: np.ndarray, 
                                 temperaturas: np.ndarray, 
                                 Tm: float) -> Dict:
    """
    Ajusta la constante k usando regresión lineal en escala logarítmica.
    
    El proceso es:
    1. Calcular ln(T - Tm) para cada punto
    2. Ajustar una recta: ln(T - Tm) = intercepto + pendiente * t
    3. La constante k = -pendiente
    
    Parámetros:
    -----------
    tiempos : np.ndarray
        Array de tiempos experimentales
    temperaturas : np.ndarray
        Array de temperaturas experimentales
    Tm : float
        Temperatura ambiente conocida
    
    Retorna:
    --------
    Dict con:
        - 'k': Constante de enfriamiento estimada
        - 'T0_estimado': Temperatura inicial estimada del modelo
        - 'R2': Coeficiente de determinación (0-1, más cercano a 1 es mejor)
        - 'RMSE': Error cuadrático medio (en °C)
        - 'pendiente': Pendiente de la recta ajustada
        - 'intercepto': Intercepto de la recta ajustada
        - 'tiempos_ajuste': Tiempos usados en el ajuste
        - 'ln_delta_T_datos': Datos transformados
        - 'ln_delta_T_modelo': Valores predichos por el modelo
        - 'temperaturas_modelo': Temperaturas predichas usando k estimada
        - 'residuos': Diferencia entre datos y modelo
        - 'n_puntos': Número de puntos usados en el ajuste
    
    Ejemplo:
    --------
    >>> tiempos = np.array([0, 5, 10, 15, 20, 25, 30])
    >>> temperaturas = np.array([100, 85, 73, 64, 57, 51, 47])
    >>> resultado = ajustar_k_regresion_lineal(tiempos, temperaturas, Tm=25)
    >>> print(f"k estimada: {resultado['k']:.4f}")
    >>> print(f"R²: {resultado['R2']:.4f}")
    """
    # Preparamos los datos en escala logarítmica
    t_validos, delta_T, ln_delta_T = preparar_datos_logaritmicos(
        tiempos, temperaturas, Tm
    )
    
    # Creamos el modelo de regresión lineal
    # sklearn requiere X en forma de matriz (n_samples, n_features)
    X = t_validos.reshape(-1, 1)
    y = ln_delta_T
    
    modelo = LinearRegression()
    modelo.fit(X, y)
    
    # Extraemos los parámetros del ajuste
    pendiente = modelo.coef_[0]  # Pendiente = -k
    intercepto = modelo.intercept_  # Intercepto = ln(T0 - Tm)
    
    # La constante k es el negativo de la pendiente
    k_estimada = -pendiente
    
    # Estimamos T0 desde el intercepto
    # intercepto = ln(T0 - Tm) → T0 = exp(intercepto) + Tm
    T0_estimado = np.exp(intercepto) + Tm
    
    # Calculamos las predicciones del modelo
    ln_delta_T_predicho = modelo.predict(X)
    
    # Métricas de calidad del ajuste
    R2 = r2_score(y, ln_delta_T_predicho)
    
    # Para RMSE, convertimos de vuelta a temperaturas
    delta_T_predicho = np.exp(ln_delta_T_predicho)
    temperaturas_modelo = delta_T_predicho + Tm
    temperaturas_datos = delta_T + Tm
    RMSE = np.sqrt(mean_squared_error(temperaturas_datos, temperaturas_modelo))
    
    # Calculamos residuos
    residuos = temperaturas_datos - temperaturas_modelo
    
    return {
        'k': k_estimada,
        'T0_estimado': T0_estimado,
        'R2': R2,
        'RMSE': RMSE,
        'pendiente': pendiente,
        'intercepto': intercepto,
        'tiempos_ajuste': t_validos,
        'ln_delta_T_datos': ln_delta_T,
        'ln_delta_T_modelo': ln_delta_T_predicho,
        'temperaturas_modelo': temperaturas_modelo,
        'temperaturas_datos': temperaturas_datos,
        'residuos': residuos,
        'n_puntos': len(t_validos),
        'Tm': Tm
    }


def validar_datos_experimentales(tiempos: List[float], 
                                   temperaturas: List[float]) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Valida y limpia los datos experimentales ingresados.
    
    Verifica:
    - Que haya la misma cantidad de tiempos y temperaturas
    - Que haya al menos 3 puntos para el ajuste
    - Que los tiempos estén en orden creciente
    - Que no haya valores negativos de tiempo
    
    Parámetros:
    -----------
    tiempos : List[float]
        Lista de tiempos
    temperaturas : List[float]
        Lista de temperaturas
    
    Retorna:
    --------
    Tuple con:
        - tiempos ordenados como np.ndarray
        - temperaturas correspondientes como np.ndarray
        - mensaje de estado (vacío si todo está bien)
    """
    # Convertimos a numpy arrays
    t = np.array(tiempos, dtype=float)
    T = np.array(temperaturas, dtype=float)
    
    mensajes = []
    
    # Verificamos que tengan la misma longitud
    if len(t) != len(T):
        return None, None, "Error: El número de tiempos y temperaturas no coincide."
    
    # Verificamos que haya suficientes puntos
    if len(t) < 3:
        return None, None, "Error: Se necesitan al menos 3 puntos para el ajuste."
    
    # Eliminamos NaN e infinitos
    mascara_validos = np.isfinite(t) & np.isfinite(T)
    t = t[mascara_validos]
    T = T[mascara_validos]
    
    n_invalidos = np.sum(~mascara_validos)
    if n_invalidos > 0:
        mensajes.append(f"Se eliminaron {n_invalidos} valores inválidos (NaN/Inf).")
    
    # Verificamos tiempos negativos
    if np.any(t < 0):
        return None, None, "Error: Los tiempos no pueden ser negativos."
    
    # Ordenamos por tiempo si no están ordenados
    if not np.all(np.diff(t) >= 0):
        indices_orden = np.argsort(t)
        t = t[indices_orden]
        T = T[indices_orden]
        mensajes.append("Datos reordenados por tiempo.")
    
    mensaje_final = " ".join(mensajes) if mensajes else ""
    
    return t, T, mensaje_final


def generar_reporte_ajuste(resultado: Dict) -> str:
    """
    Genera un reporte textual detallado del ajuste.
    
    Parámetros:
    -----------
    resultado : Dict
        Diccionario retornado por ajustar_k_regresion_lineal
    
    Retorna:
    --------
    str
        Reporte formateado
    """
    # Interpretación del R²
    if resultado['R2'] >= 0.99:
        interpretacion_R2 = "Excelente ajuste"
    elif resultado['R2'] >= 0.95:
        interpretacion_R2 = "Muy buen ajuste"
    elif resultado['R2'] >= 0.90:
        interpretacion_R2 = "Buen ajuste"
    elif resultado['R2'] >= 0.80:
        interpretacion_R2 = "Ajuste aceptable"
    else:
        interpretacion_R2 = "Ajuste deficiente - revisar datos"
    
    # Calculamos tiempo de vida media
    vida_media = np.log(2) / resultado['k'] if resultado['k'] > 0 else np.inf
    
    # Calculamos constante de tiempo
    tau = 1 / resultado['k'] if resultado['k'] > 0 else np.inf
    
    reporte = f"""
╔══════════════════════════════════════════════════════════════════╗
║            REPORTE DE AJUSTE DE DATOS EXPERIMENTALES              ║
╠══════════════════════════════════════════════════════════════════╣
║                      PARÁMETROS ESTIMADOS                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Constante de enfriamiento k:     {resultado['k']:.6f} min⁻¹              ║
║  Temperatura inicial estimada:    {resultado['T0_estimado']:.2f} °C                    ║
║  Temperatura ambiente usada:      {resultado['Tm']:.2f} °C                      ║
╠══════════════════════════════════════════════════════════════════╣
║                      MÉTRICAS DE CALIDAD                          ║
╠══════════════════════════════════════════════════════════════════╣
║  Coeficiente R²:                  {resultado['R2']:.6f}                      ║
║  Interpretación:                  {interpretacion_R2:^24} ║
║  RMSE (Error cuadrático medio):   {resultado['RMSE']:.4f} °C                     ║
║  Número de puntos usados:         {resultado['n_puntos']}                              ║
╠══════════════════════════════════════════════════════════════════╣
║                    PARÁMETROS DERIVADOS                           ║
╠══════════════════════════════════════════════════════════════════╣
║  Tiempo de vida media (t½):       {vida_media:.2f} minutos                   ║
║  Constante de tiempo (τ):         {tau:.2f} minutos                     ║
╠══════════════════════════════════════════════════════════════════╣
║                    ECUACIÓN AJUSTADA                              ║
╠══════════════════════════════════════════════════════════════════╣
║  ln(T - Tm) = {resultado['intercepto']:.4f} + ({resultado['pendiente']:.4f}) × t                    ║
║                                                                    ║
║  T(t) = {resultado['Tm']:.1f} + {resultado['T0_estimado'] - resultado['Tm']:.1f} × e^(-{resultado['k']:.4f} × t)                       ║
╚══════════════════════════════════════════════════════════════════╝
"""
    return reporte


def estimar_Tm_automatico(temperaturas: np.ndarray, 
                           tiempos: np.ndarray) -> float:
    """
    Estima la temperatura ambiente automáticamente a partir de los datos.
    
    Estrategia: Si los datos muestran una tendencia clara de enfriamiento,
    la temperatura final debería aproximarse a Tm.
    
    Parámetros:
    -----------
    temperaturas : np.ndarray
        Array de temperaturas
    tiempos : np.ndarray
        Array de tiempos
    
    Retorna:
    --------
    float
        Temperatura ambiente estimada
    """
    # Usamos el mínimo de las últimas mediciones como estimación de Tm
    # Tomamos el 20% final de los datos o al menos los últimos 3 puntos
    n_final = max(3, len(temperaturas) // 5)
    
    # Ordenamos por tiempo
    indices = np.argsort(tiempos)
    T_ordenadas = temperaturas[indices]
    
    # Promedio de las últimas temperaturas
    Tm_estimada = np.mean(T_ordenadas[-n_final:])
    
    # Ajustamos ligeramente hacia abajo (el verdadero Tm suele ser menor)
    # porque el sistema aún no ha alcanzado el equilibrio
    if T_ordenadas[0] > T_ordenadas[-1]:  # Enfriamiento
        Tm_estimada -= 2  # Restamos 2°C como corrección
    else:  # Calentamiento
        Tm_estimada += 2
    
    return Tm_estimada


def calcular_intervalo_confianza_k(resultado: Dict, 
                                     nivel_confianza: float = 0.95) -> Tuple[float, float]:
    """
    Calcula un intervalo de confianza aproximado para k.
    
    Usa el error estándar de la regresión para estimar la incertidumbre.
    
    Parámetros:
    -----------
    resultado : Dict
        Diccionario retornado por ajustar_k_regresion_lineal
    nivel_confianza : float
        Nivel de confianza (default: 0.95 = 95%)
    
    Retorna:
    --------
    Tuple[float, float]
        (k_inferior, k_superior) - Límites del intervalo
    """
    from scipy import stats
    
    n = resultado['n_puntos']
    k = resultado['k']
    
    # Error estándar aproximado de la pendiente
    # SE = RMSE_log / sqrt(sum((t - t_mean)²))
    t = resultado['tiempos_ajuste']
    ln_y = resultado['ln_delta_T_datos']
    ln_y_pred = resultado['ln_delta_T_modelo']
    
    # Residuos en escala logarítmica
    residuos_log = ln_y - ln_y_pred
    MSE_log = np.sum(residuos_log**2) / (n - 2)  # n-2 grados de libertad
    
    # Varianza del tiempo
    var_t = np.sum((t - np.mean(t))**2)
    
    # Error estándar de la pendiente
    SE_pendiente = np.sqrt(MSE_log / var_t)
    
    # Valor crítico t de Student
    t_critico = stats.t.ppf((1 + nivel_confianza) / 2, n - 2)
    
    # Intervalo para k (recordar que k = -pendiente)
    margen = t_critico * SE_pendiente
    
    k_inferior = k - margen
    k_superior = k + margen
    
    return (k_inferior, k_superior)


def parsear_datos_texto(texto: str) -> Tuple[List[float], List[float]]:
    """
    Parsea datos de texto en formato (t, T) o t,T.
    
    Acepta formatos:
    - "(t1, T1), (t2, T2), ..."
    - "t1,T1; t2,T2; ..."
    - "t1 T1\\n t2 T2\\n ..."
    
    Parámetros:
    -----------
    texto : str
        Texto con los datos
    
    Retorna:
    --------
    Tuple[List[float], List[float]]
        (lista_tiempos, lista_temperaturas)
    """
    import re
    
    tiempos = []
    temperaturas = []
    
    # Intentamos diferentes patrones
    # Patrón 1: (t, T)
    patron_parentesis = r'\(?\s*([0-9.]+)\s*[,;]\s*([0-9.]+)\s*\)?'
    
    matches = re.findall(patron_parentesis, texto)
    
    if matches:
        for t, T in matches:
            tiempos.append(float(t))
            temperaturas.append(float(T))
    else:
        # Patrón 2: líneas separadas
        lineas = texto.strip().split('\n')
        for linea in lineas:
            partes = re.split(r'[,\s;]+', linea.strip())
            if len(partes) >= 2:
                try:
                    tiempos.append(float(partes[0]))
                    temperaturas.append(float(partes[1]))
                except ValueError:
                    continue
    
    return tiempos, temperaturas
