# ============================================================================
# MAIN.PY - Punto de Entrada Principal de la Aplicación
# ============================================================================
# Este es el archivo principal que ejecuta el simulador de la
# Ley de Enfriamiento de Newton.
#
# Para ejecutar la aplicación:
#   python main.py
#
# Requisitos (instalar con pip):
#   pip install PyQt5 numpy scipy matplotlib pandas scikit-learn
#
# Estructura del proyecto:
#   - main.py       → Este archivo, punto de entrada
#   - models.py     → Ecuaciones diferenciales y soluciones
#   - simulator.py  → Simulación de líquidos y recipientes
#   - fitting.py    → Ajuste de datos experimentales
#   - interface.py  → Interfaz gráfica (GUI)
# ============================================================================

import sys
import os

# Agregamos el directorio actual al path para importar módulos
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def verificar_dependencias():
    """
    Verifica que todas las dependencias necesarias estén instaladas.
    
    Retorna:
    --------
    bool
        True si todas las dependencias están disponibles, False en caso contrario.
    str
        Mensaje con las dependencias faltantes (si las hay).
    """
    dependencias_faltantes = []
    
    # Lista de módulos requeridos
    modulos = {
        'PyQt5': 'PyQt5',
        'numpy': 'numpy',
        'scipy': 'scipy',
        'matplotlib': 'matplotlib',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn'
    }
    
    for modulo, paquete in modulos.items():
        try:
            __import__(modulo)
        except ImportError:
            dependencias_faltantes.append(paquete)
    
    if dependencias_faltantes:
        mensaje = (
            "Faltan las siguientes dependencias:\n\n"
            + "\n".join(f"  • {dep}" for dep in dependencias_faltantes)
            + "\n\nInstálalas con:\n\n"
            f"  pip install {' '.join(dependencias_faltantes)}"
        )
        return False, mensaje
    
    return True, "Todas las dependencias están instaladas."


def main():
    """
    Función principal que inicia la aplicación.
    
    Esta función:
    1. Verifica que las dependencias estén instaladas
    2. Importa el módulo de interfaz
    3. Inicia la aplicación PyQt5
    
    Retorna:
    --------
    int
        Código de salida (0 = éxito, otro = error)
    """
    print("=" * 60)
    print("   LEY DE ENFRIAMIENTO DE NEWTON - SIMULADOR AVANZADO")
    print("=" * 60)
    print()
    
    # Verificamos dependencias
    print("Verificando dependencias...")
    exito, mensaje = verificar_dependencias()
    
    if not exito:
        print("\n❌ ERROR: " + mensaje)
        print("\n" + "=" * 60)
        return 1
    
    print("✓ Todas las dependencias están instaladas.")
    print()
    
    # Mostramos información del sistema
    print("Información del sistema:")
    print(f"  • Python: {sys.version.split()[0]}")
    
    try:
        import PyQt5.QtCore
        print(f"  • PyQt5: {PyQt5.QtCore.QT_VERSION_STR}")
    except:
        pass
    
    try:
        import numpy
        print(f"  • NumPy: {numpy.__version__}")
    except:
        pass
    
    try:
        import matplotlib
        print(f"  • Matplotlib: {matplotlib.__version__}")
    except:
        pass
    
    print()
    print("Iniciando interfaz gráfica...")
    print()
    
    # Importamos e iniciamos la interfaz
    try:
        from interface import iniciar_aplicacion
        codigo_salida = iniciar_aplicacion()
        
        print()
        print("=" * 60)
        print("   Aplicación cerrada correctamente.")
        print("=" * 60)
        
        return codigo_salida
        
    except Exception as e:
        print(f"\n❌ ERROR al iniciar la aplicación: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    # Ejecutamos la función principal
    sys.exit(main())
