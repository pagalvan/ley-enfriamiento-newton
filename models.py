# ============================================================================
# MODELS.PY - Módulo de Modelos Matemáticos para la Ley de Enfriamiento de Newton
# ============================================================================
# Este módulo contiene las funciones matemáticas que describen el enfriamiento
# de un cuerpo según la Ley de Newton: dT/dt = -k(T - Tm)
# 
# Incluye:
#   - Solución analítica: T(t) = Tm + (T0 - Tm) * e^(-kt)
#   - Resolución numérica usando scipy.solve_ivp
#   - Funciones auxiliares para cálculos termodinámicos
# ============================================================================

import numpy as np
from scipy.integrate import solve_ivp
from typing import Tuple, Callable


def solucion_analitica(t: np.ndarray, T0: float, Tm: float, k: float) -> np.ndarray:
    """
    Calcula la solución analítica de la Ley de Enfriamiento de Newton.
    
    La ecuación diferencial dT/dt = -k(T - Tm) tiene solución:
    T(t) = Tm + (T0 - Tm) * e^(-kt)
    
    Parámetros:
    -----------
    t : np.ndarray
        Array de tiempos en los que calcular la temperatura (en segundos o minutos)
    T0 : float
        Temperatura inicial del cuerpo (en °C o K)
    Tm : float
        Temperatura ambiente (en °C o K)
    k : float
        Constante de enfriamiento (en 1/tiempo). Determina qué tan rápido
        se enfría el cuerpo. Valores mayores = enfriamiento más rápido.
    
    Retorna:
    --------
    np.ndarray
        Array con las temperaturas calculadas para cada tiempo t
    
    Ejemplo:
    --------
    >>> t = np.linspace(0, 60, 100)  # 0 a 60 minutos
    >>> T = solucion_analitica(t, T0=100, Tm=25, k=0.05)
    """
    # Fórmula: T(t) = Tm + (T0 - Tm) * exp(-k*t)
    # - Tm es el valor asintótico (temperatura final)
    # - (T0 - Tm) es la diferencia inicial de temperatura
    # - exp(-k*t) es el factor de decaimiento exponencial
    return Tm + (T0 - Tm) * np.exp(-k * t)


def ecuacion_diferencial(t: float, T: np.ndarray, k: float, Tm: float) -> np.ndarray:
    """
    Define la ecuación diferencial ordinaria (EDO) de la Ley de Newton.
    
    La ley de enfriamiento de Newton establece que la tasa de cambio
    de temperatura es proporcional a la diferencia entre la temperatura
    del cuerpo y la temperatura ambiente:
    
    dT/dt = -k(T - Tm)
    
    Donde:
    - El signo negativo indica que si T > Tm, el cuerpo se enfría (dT/dt < 0)
    - Si T < Tm, el cuerpo se calienta (dT/dt > 0)
    
    Parámetros:
    -----------
    t : float
        Tiempo actual (requerido por solve_ivp aunque no se usa explícitamente)
    T : np.ndarray
        Temperatura actual del cuerpo
    k : float
        Constante de enfriamiento (positiva)
    Tm : float
        Temperatura ambiente
    
    Retorna:
    --------
    np.ndarray
        La derivada dT/dt en el punto actual
    """
    return -k * (T - Tm)


def solucion_numerica(T0: float, Tm: float, k: float, 
                       t_span: Tuple[float, float], 
                       n_puntos: int = 100,
                       metodo: str = 'RK45') -> Tuple[np.ndarray, np.ndarray]:
    """
    Resuelve la EDO numéricamente usando scipy.solve_ivp.
    
    Esta función usa métodos numéricos para aproximar la solución de:
    dT/dt = -k(T - Tm), con T(0) = T0
    
    Parámetros:
    -----------
    T0 : float
        Temperatura inicial (condición inicial)
    Tm : float
        Temperatura ambiente
    k : float
        Constante de enfriamiento
    t_span : Tuple[float, float]
        Tupla (t_inicio, t_final) que define el intervalo de tiempo
    n_puntos : int, opcional
        Número de puntos para evaluar la solución (default: 100)
    metodo : str, opcional
        Método numérico a usar. Opciones:
        - 'RK45': Runge-Kutta de orden 4(5) - default
        - 'RK23': Runge-Kutta de orden 2(3)
        - 'DOP853': Runge-Kutta de orden 8
        - 'Radau': Método implícito de Radau
        - 'BDF': Fórmula de diferenciación hacia atrás
        - 'LSODA': Adams/BDF con detección automática de rigidez
    
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        - t_eval: Array de tiempos donde se evaluó la solución
        - T_sol: Array de temperaturas correspondientes
    
    Ejemplo:
    --------
    >>> t, T = solucion_numerica(T0=100, Tm=25, k=0.05, t_span=(0, 60))
    """
    # Definimos los puntos de tiempo donde queremos evaluar la solución
    t_eval = np.linspace(t_span[0], t_span[1], n_puntos)
    
    # solve_ivp resuelve: dy/dt = f(t, y), con y(t0) = y0
    # En nuestro caso: dT/dt = -k(T - Tm), con T(0) = T0
    solucion = solve_ivp(
        fun=lambda t, T: ecuacion_diferencial(t, T, k, Tm),  # La EDO a resolver
        t_span=t_span,  # Intervalo de integración
        y0=[T0],  # Condición inicial (debe ser array)
        method=metodo,  # Método numérico
        t_eval=t_eval,  # Puntos donde evaluar la solución
        dense_output=True  # Permite interpolación continua
    )
    
    return solucion.t, solucion.y[0]


def calcular_diferencia_modelos(t: np.ndarray, T0: float, Tm: float, k: float,
                                  metodo_numerico: str = 'RK45') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula la diferencia entre la solución analítica y la numérica.
    
    Esta función es útil para verificar la precisión del método numérico
    comparándolo con la solución exacta conocida.
    
    Parámetros:
    -----------
    t : np.ndarray
        Array de tiempos
    T0, Tm, k : float
        Parámetros del modelo
    metodo_numerico : str
        Método numérico a usar
    
    Retorna:
    --------
    Tuple con:
        - T_analitica: Solución analítica
        - T_numerica: Solución numérica
        - diferencia: Error absoluto |T_analitica - T_numerica|
    """
    # Calculamos la solución analítica (exacta)
    T_analitica = solucion_analitica(t, T0, Tm, k)
    
    # Calculamos la solución numérica (aproximada)
    t_num, T_numerica = solucion_numerica(
        T0, Tm, k, 
        t_span=(t[0], t[-1]), 
        n_puntos=len(t),
        metodo=metodo_numerico
    )
    
    # Error absoluto en cada punto
    diferencia = np.abs(T_analitica - T_numerica)
    
    return T_analitica, T_numerica, diferencia


def calcular_tiempo_enfriamiento(T0: float, Tm: float, k: float, 
                                   T_objetivo: float) -> float:
    """
    Calcula el tiempo necesario para alcanzar una temperatura objetivo.
    
    Despejando t de T(t) = Tm + (T0 - Tm) * e^(-kt):
    t = -ln((T_objetivo - Tm) / (T0 - Tm)) / k
    
    Parámetros:
    -----------
    T0 : float
        Temperatura inicial
    Tm : float
        Temperatura ambiente
    k : float
        Constante de enfriamiento
    T_objetivo : float
        Temperatura que se desea alcanzar
    
    Retorna:
    --------
    float
        Tiempo necesario para alcanzar T_objetivo
        Retorna np.inf si la temperatura objetivo no es alcanzable
    """
    # Verificamos que la temperatura objetivo sea alcanzable
    # Debe estar entre Tm y T0 (o viceversa si T0 < Tm)
    if T0 > Tm:  # Enfriamiento
        if not (Tm < T_objetivo <= T0):
            return np.inf
    else:  # Calentamiento
        if not (T0 <= T_objetivo < Tm):
            return np.inf
    
    # Calculamos el tiempo usando la fórmula invertida
    # t = -ln((T_objetivo - Tm) / (T0 - Tm)) / k
    ratio = (T_objetivo - Tm) / (T0 - Tm)
    if ratio <= 0:
        return np.inf
    
    return -np.log(ratio) / k


def calcular_tasa_enfriamiento(T: float, Tm: float, k: float) -> float:
    """
    Calcula la tasa instantánea de enfriamiento dT/dt.
    
    Según la Ley de Newton: dT/dt = -k(T - Tm)
    
    Parámetros:
    -----------
    T : float
        Temperatura actual
    Tm : float
        Temperatura ambiente
    k : float
        Constante de enfriamiento
    
    Retorna:
    --------
    float
        Tasa de cambio de temperatura (°C/tiempo)
        Negativo si se enfría, positivo si se calienta
    """
    return -k * (T - Tm)


def calcular_vida_media(k: float) -> float:
    """
    Calcula el tiempo de vida media del proceso de enfriamiento.
    
    La vida media (t_1/2) es el tiempo que tarda la diferencia de
    temperatura (T - Tm) en reducirse a la mitad.
    
    De T(t) = Tm + (T0 - Tm) * e^(-kt), cuando la diferencia es la mitad:
    (T0 - Tm)/2 = (T0 - Tm) * e^(-k*t_1/2)
    1/2 = e^(-k*t_1/2)
    t_1/2 = ln(2) / k
    
    Parámetros:
    -----------
    k : float
        Constante de enfriamiento
    
    Retorna:
    --------
    float
        Tiempo de vida media
    """
    return np.log(2) / k


def calcular_constante_tiempo(k: float) -> float:
    """
    Calcula la constante de tiempo τ (tau) del sistema.
    
    La constante de tiempo τ = 1/k es el tiempo que tarda el sistema
    en alcanzar aproximadamente el 63.2% de su cambio total.
    
    En t = τ: T(τ) = Tm + (T0 - Tm) * e^(-1) ≈ Tm + 0.368(T0 - Tm)
    
    Parámetros:
    -----------
    k : float
        Constante de enfriamiento
    
    Retorna:
    --------
    float
        Constante de tiempo τ
    """
    return 1.0 / k if k > 0 else np.inf


def generar_tabla_datos(t: np.ndarray, T0: float, Tm: float, k: float) -> dict:
    """
    Genera una tabla completa de datos para exportación.
    
    Calcula para cada tiempo:
    - T(t): Temperatura
    - ΔT = T(t) - Tm: Diferencia con el ambiente
    - ln(ΔT): Logaritmo de la diferencia (para análisis lineal)
    - dT/dt: Tasa de enfriamiento
    
    Parámetros:
    -----------
    t : np.ndarray
        Array de tiempos
    T0, Tm, k : float
        Parámetros del modelo
    
    Retorna:
    --------
    dict
        Diccionario con las columnas de datos
    """
    T = solucion_analitica(t, T0, Tm, k)
    delta_T = T - Tm
    
    # Evitamos log de números negativos o cero
    ln_delta_T = np.where(delta_T > 0, np.log(delta_T), np.nan)
    
    # Tasa de enfriamiento en cada punto
    dT_dt = -k * delta_T
    
    return {
        'tiempo': t,
        'temperatura': T,
        'delta_T': delta_T,
        'ln_delta_T': ln_delta_T,
        'dT_dt': dT_dt
    }
