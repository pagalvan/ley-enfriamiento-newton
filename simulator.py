# ============================================================================
# SIMULATOR.PY - Módulo de Simulación de Líquidos y Recipientes
# ============================================================================
# Este módulo contiene las propiedades físicas de diferentes líquidos y
# recipientes, así como funciones para calcular la constante k efectiva
# basándose en las características del sistema.
#
# La constante k en la Ley de Newton depende de:
#   - Propiedades del líquido (viscosidad, conductividad térmica)
#   - Propiedades del recipiente (material, forma, aislamiento)
#   - Volumen del líquido
#   - Área de superficie expuesta
# ============================================================================

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass
class PropiedadesLiquido:
    """
    Clase que almacena las propiedades físicas de un líquido.
    
    Atributos:
    ----------
    nombre : str
        Nombre del líquido
    viscosidad : float
        Viscosidad dinámica en Pa·s (Pascal-segundo)
        Afecta la convección interna del líquido
    conductividad_termica : float
        Conductividad térmica en W/(m·K)
        Determina qué tan bien conduce el calor
    calor_especifico : float
        Calor específico en J/(kg·K)
        Cantidad de energía para cambiar 1°C por kg
    densidad : float
        Densidad en kg/m³
    coeficiente_k_base : float
        Coeficiente base para calcular k (ajustado empíricamente)
        Este valor se modifica según el recipiente y volumen
    descripcion : str
        Descripción del comportamiento térmico del líquido
    """
    nombre: str
    viscosidad: float
    conductividad_termica: float
    calor_especifico: float
    densidad: float
    coeficiente_k_base: float
    descripcion: str


@dataclass
class PropiedadesRecipiente:
    """
    Clase que almacena las propiedades de un tipo de recipiente.
    
    Atributos:
    ----------
    nombre : str
        Nombre del tipo de recipiente
    factor_aislamiento : float
        Factor multiplicador del aislamiento térmico
        1.0 = sin aislamiento, <1.0 = mejor aislamiento
    factor_superficie : float
        Factor de área superficial relativa
        Mayor superficie = mayor transferencia de calor
    descripcion : str
        Descripción del recipiente y su efecto
    """
    nombre: str
    factor_aislamiento: float
    factor_superficie: float
    descripcion: str


# ============================================================================
# DICCIONARIO DE LÍQUIDOS DISPONIBLES
# ============================================================================
# Cada líquido tiene propiedades físicas reales aproximadas y un coeficiente
# k_base ajustado para que la simulación sea realista.

LIQUIDOS: Dict[str, PropiedadesLiquido] = {
    'agua': PropiedadesLiquido(
        nombre='Agua',
        viscosidad=0.001,  # Pa·s a 20°C (baja viscosidad)
        conductividad_termica=0.6,  # W/(m·K) - buena conductora
        calor_especifico=4186,  # J/(kg·K) - alto calor específico
        densidad=1000,  # kg/m³
        coeficiente_k_base=0.05,  # k medio - enfriamiento moderado
        descripcion='Viscosidad baja, buena conductividad. Enfriamiento moderado.'
    ),
    'aceite': PropiedadesLiquido(
        nombre='Aceite vegetal',
        viscosidad=0.065,  # Pa·s - viscosidad alta
        conductividad_termica=0.17,  # W/(m·K) - mala conductora
        calor_especifico=2000,  # J/(kg·K)
        densidad=920,  # kg/m³
        coeficiente_k_base=0.02,  # k bajo - enfriamiento lento
        descripcion='Alta viscosidad, baja conductividad. Enfriamiento lento.'
    ),
    'alcohol': PropiedadesLiquido(
        nombre='Alcohol etílico',
        viscosidad=0.0012,  # Pa·s - viscosidad muy baja
        conductividad_termica=0.17,  # W/(m·K)
        calor_especifico=2440,  # J/(kg·K)
        densidad=789,  # kg/m³
        coeficiente_k_base=0.08,  # k alto - enfriamiento rápido + evaporación
        descripcion='Baja viscosidad, evaporación rápida. Enfriamiento muy rápido.'
    ),
    'miel': PropiedadesLiquido(
        nombre='Miel',
        viscosidad=10.0,  # Pa·s - viscosidad extremadamente alta
        conductividad_termica=0.5,  # W/(m·K)
        calor_especifico=2500,  # J/(kg·K)
        densidad=1400,  # kg/m³
        coeficiente_k_base=0.01,  # k muy bajo - enfriamiento muy lento
        descripcion='Viscosidad extrema, sin convección. Enfriamiento muy lento.'
    )
}

# ============================================================================
# DICCIONARIO DE RECIPIENTES DISPONIBLES
# ============================================================================
# Cada recipiente modifica la constante k según su aislamiento y superficie.

RECIPIENTES: Dict[str, PropiedadesRecipiente] = {
    'ancho': PropiedadesRecipiente(
        nombre='Recipiente ancho (olla)',
        factor_aislamiento=1.0,  # Sin aislamiento especial
        factor_superficie=1.5,  # Mayor superficie expuesta al aire
        descripcion='Gran área superficial. Enfriamiento más rápido.'
    ),
    'estrecho': PropiedadesRecipiente(
        nombre='Recipiente estrecho (vaso)',
        factor_aislamiento=1.0,  # Sin aislamiento especial
        factor_superficie=0.8,  # Menor superficie relativa
        descripcion='Menor área superficial. Enfriamiento más lento.'
    ),
    'termo': PropiedadesRecipiente(
        nombre='Termo aislante',
        factor_aislamiento=0.1,  # Muy buen aislamiento (reduce k al 10%)
        factor_superficie=0.5,  # Superficie reducida
        descripcion='Excelente aislamiento térmico. Enfriamiento muy lento.'
    ),
    'vidrio': PropiedadesRecipiente(
        nombre='Recipiente de vidrio',
        factor_aislamiento=0.9,  # Algo de aislamiento
        factor_superficie=1.0,  # Superficie normal
        descripcion='Aislamiento moderado. Enfriamiento normal.'
    )
}


def calcular_k_efectivo(liquido: str, recipiente: str, volumen_ml: float,
                         k_base_override: float = None) -> Tuple[float, str]:
    """
    Calcula la constante de enfriamiento k efectiva para un sistema específico.
    
    La constante k depende de múltiples factores:
    - Propiedades intrínsecas del líquido (viscosidad, conductividad)
    - Características del recipiente (aislamiento, superficie)
    - Volumen del líquido (mayor volumen = enfriamiento más lento)
    
    Fórmula utilizada:
    k_efectivo = k_base * factor_aislamiento * factor_superficie * factor_volumen
    
    Donde factor_volumen = (100 / volumen)^0.3 para normalizar a 100ml
    
    Parámetros:
    -----------
    liquido : str
        Clave del líquido en el diccionario LIQUIDOS
    recipiente : str
        Clave del recipiente en el diccionario RECIPIENTES
    volumen_ml : float
        Volumen del líquido en mililitros
    k_base_override : float, opcional
        Si se proporciona, usa este valor en lugar del k_base del líquido
    
    Retorna:
    --------
    Tuple[float, str]
        - k_efectivo: La constante de enfriamiento calculada
        - descripcion: Texto explicativo del cálculo
    """
    # Validamos que existan el líquido y recipiente
    if liquido not in LIQUIDOS:
        raise ValueError(f"Líquido '{liquido}' no reconocido. "
                        f"Opciones: {list(LIQUIDOS.keys())}")
    if recipiente not in RECIPIENTES:
        raise ValueError(f"Recipiente '{recipiente}' no reconocido. "
                        f"Opciones: {list(RECIPIENTES.keys())}")
    
    # Obtenemos las propiedades
    props_liquido = LIQUIDOS[liquido]
    props_recipiente = RECIPIENTES[recipiente]
    
    # k base del líquido (o el override si se proporciona)
    k_base = k_base_override if k_base_override is not None else props_liquido.coeficiente_k_base
    
    # Factor de volumen: mayor volumen = menor k
    # Usamos una potencia de 0.3 para que el efecto no sea lineal
    # Normalizamos a 100ml como referencia
    volumen_ml = max(volumen_ml, 1)  # Evitamos división por cero
    factor_volumen = (100 / volumen_ml) ** 0.3
    
    # Factor de viscosidad: mayor viscosidad = menor convección = menor k efectivo
    # Normalizamos respecto al agua (viscosidad ~0.001)
    factor_viscosidad = min(1.0, 0.001 / props_liquido.viscosidad) ** 0.1
    
    # Calculamos k efectivo
    k_efectivo = (k_base * 
                  props_recipiente.factor_aislamiento * 
                  props_recipiente.factor_superficie * 
                  factor_volumen)
    
    # Generamos descripción del cálculo
    descripcion = (
        f"Cálculo de k efectivo:\n"
        f"  • Líquido: {props_liquido.nombre}\n"
        f"    - {props_liquido.descripcion}\n"
        f"    - k base: {k_base:.4f}\n"
        f"  • Recipiente: {props_recipiente.nombre}\n"
        f"    - {props_recipiente.descripcion}\n"
        f"    - Factor aislamiento: {props_recipiente.factor_aislamiento:.2f}\n"
        f"    - Factor superficie: {props_recipiente.factor_superficie:.2f}\n"
        f"  • Volumen: {volumen_ml:.0f} ml\n"
        f"    - Factor volumen: {factor_volumen:.3f}\n"
        f"  • k efectivo final: {k_efectivo:.4f}"
    )
    
    return k_efectivo, descripcion


def obtener_propiedades_liquido(liquido: str) -> PropiedadesLiquido:
    """
    Obtiene las propiedades de un líquido.
    
    Parámetros:
    -----------
    liquido : str
        Clave del líquido ('agua', 'aceite', 'alcohol', 'miel')
    
    Retorna:
    --------
    PropiedadesLiquido
        Objeto con todas las propiedades del líquido
    """
    if liquido not in LIQUIDOS:
        raise ValueError(f"Líquido '{liquido}' no reconocido")
    return LIQUIDOS[liquido]


def obtener_propiedades_recipiente(recipiente: str) -> PropiedadesRecipiente:
    """
    Obtiene las propiedades de un recipiente.
    
    Parámetros:
    -----------
    recipiente : str
        Clave del recipiente ('ancho', 'estrecho', 'termo', 'vidrio')
    
    Retorna:
    --------
    PropiedadesRecipiente
        Objeto con todas las propiedades del recipiente
    """
    if recipiente not in RECIPIENTES:
        raise ValueError(f"Recipiente '{recipiente}' no reconocido")
    return RECIPIENTES[recipiente]


def listar_liquidos() -> list:
    """
    Retorna una lista con los nombres de todos los líquidos disponibles.
    """
    return list(LIQUIDOS.keys())


def listar_recipientes() -> list:
    """
    Retorna una lista con los nombres de todos los recipientes disponibles.
    """
    return list(RECIPIENTES.keys())


def comparar_liquidos(recipiente: str, volumen_ml: float, 
                       T0: float, Tm: float,
                       tiempo_max: float = 60,
                       n_puntos: int = 100) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """
    Compara el enfriamiento de todos los líquidos disponibles.
    
    Esta función calcula las curvas de enfriamiento para todos los líquidos
    en el diccionario LIQUIDOS, usando el mismo recipiente y condiciones.
    
    Parámetros:
    -----------
    recipiente : str
        Tipo de recipiente a usar
    volumen_ml : float
        Volumen del líquido en ml
    T0 : float
        Temperatura inicial
    Tm : float
        Temperatura ambiente
    tiempo_max : float
        Tiempo máximo de simulación (en minutos)
    n_puntos : int
        Número de puntos de la curva
    
    Retorna:
    --------
    Dict[str, Tuple[np.ndarray, np.ndarray, float]]
        Diccionario donde cada clave es el nombre del líquido y el valor
        es una tupla (tiempos, temperaturas, k_efectivo)
    """
    from models import solucion_analitica
    
    resultados = {}
    t = np.linspace(0, tiempo_max, n_puntos)
    
    for nombre_liquido in LIQUIDOS:
        # Calculamos k efectivo para este líquido
        k_efectivo, _ = calcular_k_efectivo(nombre_liquido, recipiente, volumen_ml)
        
        # Calculamos la curva de enfriamiento
        T = solucion_analitica(t, T0, Tm, k_efectivo)
        
        resultados[nombre_liquido] = (t, T, k_efectivo)
    
    return resultados


def calcular_energia_perdida(T0: float, T_final: float, 
                              volumen_ml: float, liquido: str) -> float:
    """
    Calcula la energía térmica perdida durante el enfriamiento.
    
    Q = m * c * ΔT
    
    Donde:
    - m = masa del líquido (densidad × volumen)
    - c = calor específico
    - ΔT = cambio de temperatura
    
    Parámetros:
    -----------
    T0 : float
        Temperatura inicial (°C)
    T_final : float
        Temperatura final (°C)
    volumen_ml : float
        Volumen en mililitros
    liquido : str
        Tipo de líquido
    
    Retorna:
    --------
    float
        Energía perdida en Julios (J)
    """
    props = obtener_propiedades_liquido(liquido)
    
    # Convertimos volumen de ml a m³
    volumen_m3 = volumen_ml * 1e-6
    
    # Calculamos la masa
    masa_kg = props.densidad * volumen_m3
    
    # Calculamos el cambio de temperatura
    delta_T = T0 - T_final
    
    # Calculamos la energía: Q = m * c * ΔT
    energia_J = masa_kg * props.calor_especifico * delta_T
    
    return energia_J


def obtener_info_sistema(liquido: str, recipiente: str, 
                          volumen_ml: float) -> str:
    """
    Genera un resumen informativo del sistema configurado.
    
    Parámetros:
    -----------
    liquido, recipiente : str
        Tipo de líquido y recipiente
    volumen_ml : float
        Volumen del líquido
    
    Retorna:
    --------
    str
        Texto con información detallada del sistema
    """
    props_liq = obtener_propiedades_liquido(liquido)
    props_rec = obtener_propiedades_recipiente(recipiente)
    k_eff, _ = calcular_k_efectivo(liquido, recipiente, volumen_ml)
    
    # Calculamos masa
    volumen_m3 = volumen_ml * 1e-6
    masa = props_liq.densidad * volumen_m3 * 1000  # en gramos
    
    info = f"""
╔════════════════════════════════════════════════════════════════╗
║                    INFORMACIÓN DEL SISTEMA                      ║
╠════════════════════════════════════════════════════════════════╣
║ LÍQUIDO: {props_liq.nombre:^52} ║
║   • Viscosidad: {props_liq.viscosidad:.4f} Pa·s                              ║
║   • Conductividad térmica: {props_liq.conductividad_termica:.2f} W/(m·K)                   ║
║   • Calor específico: {props_liq.calor_especifico:.0f} J/(kg·K)                        ║
║   • Densidad: {props_liq.densidad:.0f} kg/m³                                    ║
╠════════════════════════════════════════════════════════════════╣
║ RECIPIENTE: {props_rec.nombre:^49} ║
║   • Factor de aislamiento: {props_rec.factor_aislamiento:.2f}                           ║
║   • Factor de superficie: {props_rec.factor_superficie:.2f}                            ║
╠════════════════════════════════════════════════════════════════╣
║ VOLUMEN: {volumen_ml:.0f} ml ({masa:.1f} g de {props_liq.nombre.lower():^20})     ║
║ CONSTANTE k EFECTIVA: {k_eff:.4f} min⁻¹                            ║
╚════════════════════════════════════════════════════════════════╝
"""
    return info
