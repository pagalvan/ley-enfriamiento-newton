# 🌡️ Ley de Enfriamiento de Newton - Simulador Avanzado

Simulador interactivo con interfaz gráfica (PyQt5) para estudiar la **Ley de Enfriamiento de Newton**.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Descripción

Este programa simula el enfriamiento de diferentes líquidos según la Ley de Newton:

$$\frac{dT}{dt} = -k(T - T_m)$$

Con solución analítica:

$$T(t) = T_m + (T_0 - T_m)e^{-kt}$$

## 🚀 Características

- **Interfaz gráfica moderna** con PyQt5
- **Simulación de 4 líquidos**: Agua, Aceite, Alcohol, Miel
- **4 tipos de recipientes**: Ancho, Estrecho, Termo, Vidrio
- **Solución analítica y numérica** (Runge-Kutta 4/5)
- **Ajuste de datos experimentales** con regresión lineal
- **Exportación** a CSV, PNG y JSON
- **Gráficas interactivas** con matplotlib

## 📦 Instalación

```bash
# Clonar el repositorio
git clone https://github.com/TU_USUARIO/ley-enfriamiento-newton.git
cd ley-enfriamiento-newton

# Instalar dependencias
pip install PyQt5 numpy scipy matplotlib pandas scikit-learn
```

## ▶️ Uso

```bash
python main.py
```

## 📁 Estructura del Proyecto

```
ecuaciones/
├── main.py          # Punto de entrada
├── models.py        # Ecuaciones diferenciales y soluciones
├── simulator.py     # Propiedades de líquidos y recipientes
├── fitting.py       # Ajuste de datos experimentales
├── interface.py     # Interfaz gráfica (GUI)
└── README.md
```

## 🧪 Líquidos Disponibles

| Líquido | Viscosidad | k base | Comportamiento |
|---------|------------|--------|----------------|
| Agua | Baja | 0.05 | Enfriamiento moderado |
| Aceite | Alta | 0.02 | Enfriamiento lento |
| Alcohol | Muy baja | 0.08 | Enfriamiento rápido |
| Miel | Extrema | 0.01 | Enfriamiento muy lento |

## 📊 Funcionalidades

1. **Simular Enfriamiento**: Visualiza la curva T(t)
2. **Resolver EDO Numéricamente**: Usa scipy.solve_ivp
3. **Comparar Líquidos**: Gráfica comparativa
4. **Ajustar k**: Regresión lineal con datos experimentales
5. **Exportar**: CSV, PNG, JSON

## 📝 Licencia

MIT License - Uso libre para fines educativos.

## 👤 Autor

Desarrollado como proyecto educativo para el estudio de ecuaciones diferenciales.
