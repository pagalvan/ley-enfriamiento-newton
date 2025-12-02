# ============================================================================
# INTERFACE.PY - Interfaz Gráfica Principal (GUI)
# ============================================================================
# Este módulo implementa la interfaz gráfica de usuario usando PyQt5.
# 
# La interfaz incluye:
#   - Panel de parámetros con sliders y cajas de texto
#   - Selección de líquido y recipiente
#   - Botones de acción (simular, comparar, exportar, etc.)
#   - Gráfica integrada con matplotlib
#   - Panel de resultados y estadísticas
#
# La estructura usa QMainWindow con un layout central que organiza
# todos los elementos de forma clara y moderna.
# ============================================================================

import sys
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

# Importaciones de PyQt5
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QSpinBox, QDoubleSpinBox, QComboBox, QPushButton,
    QGroupBox, QTabWidget, QTextEdit, QFileDialog, QMessageBox,
    QSplitter, QFrame, QGridLayout, QLineEdit, QPlainTextEdit,
    QSizePolicy, QScrollArea
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QPalette, QColor, QIcon

# Matplotlib integrado en PyQt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Importamos nuestros módulos
from models import (
    solucion_analitica, solucion_numerica, 
    calcular_diferencia_modelos, generar_tabla_datos,
    calcular_tiempo_enfriamiento, calcular_vida_media
)
from simulator import (
    LIQUIDOS, RECIPIENTES, calcular_k_efectivo,
    comparar_liquidos, obtener_info_sistema
)
from fitting import (
    ajustar_k_regresion_lineal, validar_datos_experimentales,
    generar_reporte_ajuste, parsear_datos_texto
)


class GraficaMatplotlib(QWidget):
    """
    Widget personalizado que integra matplotlib en PyQt5.
    
    Este widget contiene:
    - Un canvas de matplotlib para dibujar gráficas
    - Una barra de herramientas para navegación (zoom, pan, guardar)
    
    Atributos:
    ----------
    figure : Figure
        Objeto Figure de matplotlib
    canvas : FigureCanvas
        Canvas que renderiza la figura
    toolbar : NavigationToolbar
        Barra de herramientas de navegación
    ax : Axes
        Ejes principales de la gráfica
    """
    
    def __init__(self, parent=None):
        """Inicializa el widget con una figura vacía."""
        super().__init__(parent)
        
        # Creamos la figura de matplotlib
        # figsize define el tamaño en pulgadas (ancho, alto)
        # dpi define la resolución (puntos por pulgada)
        self.figure = Figure(figsize=(8, 6), dpi=100, facecolor='#f5f5f5')
        
        # El canvas es el widget que renderiza la figura
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Barra de herramientas para interactuar con la gráfica
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        # Layout vertical: toolbar arriba, canvas abajo
        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)
        
        # Creamos los ejes iniciales
        self.ax = self.figure.add_subplot(111)
        self.configurar_estilo_grafica()
    
    def configurar_estilo_grafica(self):
        """Configura el estilo visual de la gráfica."""
        self.ax.set_facecolor('#ffffff')
        self.ax.grid(True, linestyle='--', alpha=0.7)
        self.ax.set_xlabel('Tiempo (min)', fontsize=11)
        self.ax.set_ylabel('Temperatura (°C)', fontsize=11)
        self.ax.set_title('Ley de Enfriamiento de Newton', fontsize=13, fontweight='bold')
    
    def limpiar(self):
        """Limpia la gráfica actual."""
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.configurar_estilo_grafica()
        self.canvas.draw()
    
    def graficar_enfriamiento(self, t, T, T0, Tm, k, titulo=None):
        """
        Grafica una curva de enfriamiento.
        
        Parámetros:
        -----------
        t : np.ndarray
            Array de tiempos
        T : np.ndarray
            Array de temperaturas
        T0 : float
            Temperatura inicial
        Tm : float
            Temperatura ambiente
        k : float
            Constante de enfriamiento
        titulo : str, opcional
            Título personalizado
        """
        self.limpiar()
        
        # Graficamos la curva de enfriamiento
        self.ax.plot(t, T, 'b-', linewidth=2, label=f'T(t) = {Tm:.1f} + ({T0:.1f} - {Tm:.1f})e^(-{k:.4f}t)')
        
        # Líneas de referencia
        self.ax.axhline(y=Tm, color='r', linestyle='--', alpha=0.7, label=f'Temperatura ambiente: {Tm:.1f}°C')
        self.ax.axhline(y=T0, color='g', linestyle=':', alpha=0.5, label=f'Temperatura inicial: {T0:.1f}°C')
        
        # Calculamos y marcamos la vida media
        t_medio = calcular_vida_media(k)
        T_medio = solucion_analitica(np.array([t_medio]), T0, Tm, k)[0]
        if t_medio <= t[-1]:
            self.ax.plot(t_medio, T_medio, 'ro', markersize=8)
            self.ax.annotate(f't½ = {t_medio:.1f} min', 
                           xy=(t_medio, T_medio), 
                           xytext=(t_medio + 2, T_medio + 5),
                           fontsize=9,
                           arrowprops=dict(arrowstyle='->', color='red'))
        
        # Configuración final
        if titulo:
            self.ax.set_title(titulo, fontsize=13, fontweight='bold')
        else:
            self.ax.set_title(f'Enfriamiento: k = {k:.4f} min⁻¹', fontsize=13, fontweight='bold')
        
        self.ax.legend(loc='upper right', fontsize=9)
        self.ax.set_xlim(t[0], t[-1])
        self.figure.tight_layout()
        self.canvas.draw()
    
    def graficar_comparacion_liquidos(self, resultados, T0, Tm, recipiente):
        """
        Grafica la comparación entre diferentes líquidos.
        
        Parámetros:
        -----------
        resultados : Dict
            Diccionario con resultados de comparar_liquidos
        T0, Tm : float
            Temperaturas inicial y ambiente
        recipiente : str
            Tipo de recipiente usado
        """
        self.limpiar()
        
        # Colores para cada líquido
        colores = {'agua': '#1f77b4', 'aceite': '#ff7f0e', 
                   'alcohol': '#2ca02c', 'miel': '#d62728'}
        
        for liquido, (t, T, k) in resultados.items():
            props = LIQUIDOS[liquido]
            color = colores.get(liquido, '#333333')
            self.ax.plot(t, T, color=color, linewidth=2, 
                        label=f'{props.nombre} (k={k:.4f})')
        
        # Línea de temperatura ambiente
        self.ax.axhline(y=Tm, color='gray', linestyle='--', alpha=0.7, 
                       label=f'T ambiente: {Tm:.1f}°C')
        
        self.ax.set_title(f'Comparación de Líquidos - {RECIPIENTES[recipiente].nombre}', 
                         fontsize=13, fontweight='bold')
        self.ax.legend(loc='upper right', fontsize=9)
        self.figure.tight_layout()
        self.canvas.draw()
    
    def graficar_ajuste(self, resultado, mostrar_log=True):
        """
        Grafica los datos experimentales junto con el modelo ajustado.
        
        Parámetros:
        -----------
        resultado : Dict
            Diccionario retornado por ajustar_k_regresion_lineal
        mostrar_log : bool
            Si True, muestra también el gráfico en escala logarítmica
        """
        self.figure.clear()
        
        if mostrar_log:
            # Dos subplots: normal y logarítmico
            ax1 = self.figure.add_subplot(121)
            ax2 = self.figure.add_subplot(122)
        else:
            ax1 = self.figure.add_subplot(111)
            ax2 = None
        
        t = resultado['tiempos_ajuste']
        T_datos = resultado['temperaturas_datos']
        T_modelo = resultado['temperaturas_modelo']
        Tm = resultado['Tm']
        k = resultado['k']
        
        # Gráfica 1: Temperatura vs Tiempo
        ax1.scatter(t, T_datos, color='blue', s=60, zorder=5, 
                   label='Datos experimentales', edgecolors='black')
        
        # Curva del modelo ajustado (extendida para mejor visualización)
        t_ext = np.linspace(0, max(t) * 1.1, 100)
        T0_est = resultado['T0_estimado']
        T_modelo_ext = solucion_analitica(t_ext, T0_est, Tm, k)
        ax1.plot(t_ext, T_modelo_ext, 'r-', linewidth=2, 
                label=f'Modelo: k = {k:.4f}')
        
        ax1.axhline(y=Tm, color='gray', linestyle='--', alpha=0.7,
                   label=f'T ambiente: {Tm:.1f}°C')
        
        ax1.set_xlabel('Tiempo (min)', fontsize=11)
        ax1.set_ylabel('Temperatura (°C)', fontsize=11)
        ax1.set_title(f'Ajuste de Datos (R² = {resultado["R2"]:.4f})', 
                     fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # Gráfica 2: Escala logarítmica (linealización)
        if ax2:
            ax2.scatter(t, resultado['ln_delta_T_datos'], color='blue', s=60, 
                       zorder=5, label='ln(T - Tm) datos', edgecolors='black')
            ax2.plot(t, resultado['ln_delta_T_modelo'], 'r-', linewidth=2,
                    label=f'Ajuste lineal: pendiente = {resultado["pendiente"]:.4f}')
            
            ax2.set_xlabel('Tiempo (min)', fontsize=11)
            ax2.set_ylabel('ln(T - Tm)', fontsize=11)
            ax2.set_title('Linealización (Escala Logarítmica)', 
                         fontsize=12, fontweight='bold')
            ax2.legend(loc='upper right', fontsize=9)
            ax2.grid(True, linestyle='--', alpha=0.7)
        
        self.figure.tight_layout()
        self.canvas.draw()
    
    def graficar_comparacion_modelos(self, t, T_analitica, T_numerica, diferencia, k):
        """
        Grafica la comparación entre solución analítica y numérica.
        
        Parámetros:
        -----------
        t : np.ndarray
            Array de tiempos
        T_analitica, T_numerica : np.ndarray
            Soluciones analítica y numérica
        diferencia : np.ndarray
            Error absoluto
        k : float
            Constante de enfriamiento
        """
        self.figure.clear()
        
        # Dos subplots
        ax1 = self.figure.add_subplot(121)
        ax2 = self.figure.add_subplot(122)
        
        # Gráfica 1: Ambas soluciones
        ax1.plot(t, T_analitica, 'b-', linewidth=2, label='Solución Analítica')
        ax1.plot(t, T_numerica, 'r--', linewidth=2, label='Solución Numérica (RK45)')
        ax1.set_xlabel('Tiempo (min)', fontsize=11)
        ax1.set_ylabel('Temperatura (°C)', fontsize=11)
        ax1.set_title('Comparación de Métodos de Solución', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # Gráfica 2: Error
        ax2.semilogy(t, diferencia + 1e-15, 'g-', linewidth=2)  # +epsilon para evitar log(0)
        ax2.set_xlabel('Tiempo (min)', fontsize=11)
        ax2.set_ylabel('Error Absoluto |T_a - T_n|', fontsize=11)
        ax2.set_title('Error del Método Numérico', fontsize=12, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        self.figure.tight_layout()
        self.canvas.draw()
    
    def guardar_grafica(self, ruta):
        """Guarda la gráfica actual en un archivo PNG."""
        self.figure.savefig(ruta, dpi=150, bbox_inches='tight', facecolor='white')


class VentanaPrincipal(QMainWindow):
    """
    Ventana principal de la aplicación.
    
    Esta clase organiza toda la interfaz gráfica y maneja las
    interacciones del usuario con los diferentes componentes.
    
    Estructura:
    - Menú lateral izquierdo: parámetros y controles
    - Panel central: gráfica de matplotlib
    - Panel inferior: resultados y logs
    """
    
    def __init__(self):
        """Inicializa la ventana principal y todos sus componentes."""
        super().__init__()
        
        # Configuración de la ventana
        self.setWindowTitle("Ley de Enfriamiento de Newton - Simulador Avanzado")
        self.setMinimumSize(1200, 800)
        
        # Aplicamos estilo moderno
        self.aplicar_estilo()
        
        # Widget central
        widget_central = QWidget()
        self.setCentralWidget(widget_central)
        
        # Layout principal horizontal
        layout_principal = QHBoxLayout(widget_central)
        layout_principal.setSpacing(10)
        layout_principal.setContentsMargins(10, 10, 10, 10)
        
        # ====== PANEL IZQUIERDO: Controles ======
        panel_controles = self.crear_panel_controles()
        
        # ====== PANEL DERECHO: Gráfica y Resultados ======
        panel_derecho = QSplitter(Qt.Vertical)
        
        # Gráfica de matplotlib
        self.grafica = GraficaMatplotlib()
        panel_derecho.addWidget(self.grafica)
        
        # Panel de resultados (texto)
        grupo_resultados = QGroupBox("📊 Resultados y Estadísticas")
        grupo_resultados.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_resultados = QVBoxLayout(grupo_resultados)
        
        self.texto_resultados = QTextEdit()
        self.texto_resultados.setReadOnly(True)
        self.texto_resultados.setFont(QFont("Consolas", 10))
        self.texto_resultados.setMaximumHeight(200)
        layout_resultados.addWidget(self.texto_resultados)
        
        panel_derecho.addWidget(grupo_resultados)
        panel_derecho.setSizes([600, 200])
        
        # Agregamos al layout principal
        layout_principal.addWidget(panel_controles, 1)
        layout_principal.addWidget(panel_derecho, 3)
        
        # Mostramos instrucciones iniciales
        self.mostrar_instrucciones()
    
    def aplicar_estilo(self):
        """Aplica un estilo moderno a toda la aplicación."""
        estilo = """
            QMainWindow {
                background-color: #f0f4f8;
            }
            QGroupBox {
                border: 2px solid #c0d0e0;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
                background-color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #2c3e50;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 15px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1c5980;
            }
            QPushButton#btn_peligro {
                background-color: #e74c3c;
            }
            QPushButton#btn_peligro:hover {
                background-color: #c0392b;
            }
            QPushButton#btn_exito {
                background-color: #27ae60;
            }
            QPushButton#btn_exito:hover {
                background-color: #1e8449;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #dfe6e9;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #3498db;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #2980b9;
            }
            QComboBox {
                border: 2px solid #c0d0e0;
                border-radius: 5px;
                padding: 5px;
                background: white;
            }
            QSpinBox, QDoubleSpinBox {
                border: 2px solid #c0d0e0;
                border-radius: 5px;
                padding: 5px;
                background: white;
            }
            QTextEdit {
                border: 2px solid #c0d0e0;
                border-radius: 5px;
                background-color: #fafafa;
            }
            QLabel {
                color: #2c3e50;
            }
        """
        self.setStyleSheet(estilo)
    
    def crear_panel_controles(self):
        """Crea el panel lateral con todos los controles."""
        # Scroll area para que los controles sean accesibles si la ventana es pequeña
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(380)
        scroll.setMinimumWidth(350)
        
        contenedor = QWidget()
        layout = QVBoxLayout(contenedor)
        layout.setSpacing(10)
        
        # ====== PARÁMETROS FÍSICOS ======
        grupo_params = QGroupBox("🌡️ Parámetros Físicos")
        grupo_params.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_params = QGridLayout(grupo_params)
        
        # T0 - Temperatura inicial
        layout_params.addWidget(QLabel("Temperatura Inicial (T₀):"), 0, 0)
        self.spin_T0 = QDoubleSpinBox()
        self.spin_T0.setRange(-50, 200)
        self.spin_T0.setValue(100)
        self.spin_T0.setSuffix(" °C")
        self.spin_T0.setDecimals(1)
        layout_params.addWidget(self.spin_T0, 0, 1)
        
        # Tm - Temperatura ambiente
        layout_params.addWidget(QLabel("Temperatura Ambiente (Tm):"), 1, 0)
        self.spin_Tm = QDoubleSpinBox()
        self.spin_Tm.setRange(-50, 100)
        self.spin_Tm.setValue(25)
        self.spin_Tm.setSuffix(" °C")
        self.spin_Tm.setDecimals(1)
        layout_params.addWidget(self.spin_Tm, 1, 1)
        
        # k - Constante de enfriamiento
        layout_params.addWidget(QLabel("Constante k:"), 2, 0)
        self.spin_k = QDoubleSpinBox()
        self.spin_k.setRange(0.001, 1.0)
        self.spin_k.setValue(0.05)
        self.spin_k.setSuffix(" min⁻¹")
        self.spin_k.setDecimals(4)
        self.spin_k.setSingleStep(0.001)
        layout_params.addWidget(self.spin_k, 2, 1)
        
        # Slider para k
        self.slider_k = QSlider(Qt.Horizontal)
        self.slider_k.setRange(1, 1000)
        self.slider_k.setValue(50)
        self.slider_k.valueChanged.connect(self.actualizar_k_desde_slider)
        layout_params.addWidget(self.slider_k, 3, 0, 1, 2)
        
        # Volumen
        layout_params.addWidget(QLabel("Volumen del líquido:"), 4, 0)
        self.spin_volumen = QSpinBox()
        self.spin_volumen.setRange(10, 5000)
        self.spin_volumen.setValue(250)
        self.spin_volumen.setSuffix(" ml")
        layout_params.addWidget(self.spin_volumen, 4, 1)
        
        # Tiempo de simulación
        layout_params.addWidget(QLabel("Tiempo de simulación:"), 5, 0)
        self.spin_tiempo = QSpinBox()
        self.spin_tiempo.setRange(1, 500)
        self.spin_tiempo.setValue(60)
        self.spin_tiempo.setSuffix(" min")
        layout_params.addWidget(self.spin_tiempo, 5, 1)
        
        layout.addWidget(grupo_params)
        
        # ====== SELECCIÓN DE SISTEMA ======
        grupo_sistema = QGroupBox("🧪 Configuración del Sistema")
        grupo_sistema.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_sistema = QGridLayout(grupo_sistema)
        
        # Tipo de líquido
        layout_sistema.addWidget(QLabel("Tipo de Líquido:"), 0, 0)
        self.combo_liquido = QComboBox()
        for key, props in LIQUIDOS.items():
            self.combo_liquido.addItem(f"{props.nombre}", key)
        layout_sistema.addWidget(self.combo_liquido, 0, 1)
        
        # Tipo de recipiente
        layout_sistema.addWidget(QLabel("Tipo de Recipiente:"), 1, 0)
        self.combo_recipiente = QComboBox()
        for key, props in RECIPIENTES.items():
            self.combo_recipiente.addItem(f"{props.nombre}", key)
        layout_sistema.addWidget(self.combo_recipiente, 1, 1)
        
        # Checkbox para usar k calculado automáticamente
        self.btn_calcular_k = QPushButton("🔄 Calcular k Automáticamente")
        self.btn_calcular_k.clicked.connect(self.calcular_k_automatico)
        layout_sistema.addWidget(self.btn_calcular_k, 2, 0, 1, 2)
        
        layout.addWidget(grupo_sistema)
        
        # ====== BOTONES DE ACCIÓN ======
        grupo_acciones = QGroupBox("⚡ Acciones")
        grupo_acciones.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_acciones = QVBoxLayout(grupo_acciones)
        
        # Botón principal de simulación
        self.btn_simular = QPushButton("🚀 Simular Enfriamiento")
        self.btn_simular.setObjectName("btn_exito")
        self.btn_simular.clicked.connect(self.simular_enfriamiento)
        layout_acciones.addWidget(self.btn_simular)
        
        # Resolver EDO numéricamente
        self.btn_numerico = QPushButton("📐 Resolver EDO Numéricamente")
        self.btn_numerico.clicked.connect(self.resolver_edo_numerica)
        layout_acciones.addWidget(self.btn_numerico)
        
        # Comparar líquidos
        self.btn_comparar = QPushButton("📊 Comparar Líquidos")
        self.btn_comparar.clicked.connect(self.comparar_liquidos_graficamente)
        layout_acciones.addWidget(self.btn_comparar)
        
        # Comparar analítico vs numérico
        self.btn_comparar_modelos = QPushButton("🔬 Comparar Analítico vs Numérico")
        self.btn_comparar_modelos.clicked.connect(self.comparar_modelos)
        layout_acciones.addWidget(self.btn_comparar_modelos)
        
        layout.addWidget(grupo_acciones)
        
        # ====== AJUSTE DE DATOS ======
        grupo_ajuste = QGroupBox("📈 Ajustar k con Datos Experimentales")
        grupo_ajuste.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_ajuste = QVBoxLayout(grupo_ajuste)
        
        lbl_instrucciones = QLabel("Ingrese datos (t, T) separados por comas o líneas:")
        lbl_instrucciones.setWordWrap(True)
        layout_ajuste.addWidget(lbl_instrucciones)
        
        self.texto_datos = QPlainTextEdit()
        self.texto_datos.setPlaceholderText("Ejemplo:\n0, 100\n5, 85\n10, 73\n15, 64\n20, 57")
        self.texto_datos.setMaximumHeight(100)
        layout_ajuste.addWidget(self.texto_datos)
        
        self.btn_ajustar = QPushButton("📉 Ajustar Modelo")
        self.btn_ajustar.clicked.connect(self.ajustar_datos)
        layout_ajuste.addWidget(self.btn_ajustar)
        
        layout.addWidget(grupo_ajuste)
        
        # ====== EXPORTACIÓN ======
        grupo_export = QGroupBox("💾 Exportación")
        grupo_export.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout_export = QVBoxLayout(grupo_export)
        
        self.btn_exportar_csv = QPushButton("📄 Exportar Tabla CSV")
        self.btn_exportar_csv.clicked.connect(self.exportar_csv)
        layout_export.addWidget(self.btn_exportar_csv)
        
        self.btn_guardar_grafica = QPushButton("🖼️ Guardar Gráfica PNG")
        self.btn_guardar_grafica.clicked.connect(self.guardar_grafica)
        layout_export.addWidget(self.btn_guardar_grafica)
        
        self.btn_exportar_json = QPushButton("📋 Exportar Parámetros JSON")
        self.btn_exportar_json.clicked.connect(self.exportar_json)
        layout_export.addWidget(self.btn_exportar_json)
        
        layout.addWidget(grupo_export)
        
        # Espaciador al final
        layout.addStretch()
        
        scroll.setWidget(contenedor)
        return scroll
    
    def actualizar_k_desde_slider(self, valor):
        """Actualiza el valor de k desde el slider."""
        # Conversión: slider va de 1 a 1000, k va de 0.001 a 1.0
        k = valor / 1000.0
        self.spin_k.setValue(k)
    
    def calcular_k_automatico(self):
        """Calcula k automáticamente basándose en el líquido y recipiente."""
        liquido = self.combo_liquido.currentData()
        recipiente = self.combo_recipiente.currentData()
        volumen = self.spin_volumen.value()
        
        k_efectivo, descripcion = calcular_k_efectivo(liquido, recipiente, volumen)
        
        # Actualizamos el valor de k
        self.spin_k.setValue(k_efectivo)
        self.slider_k.setValue(int(k_efectivo * 1000))
        
        # Mostramos la descripción
        self.texto_resultados.setText(descripcion)
    
    def obtener_parametros(self):
        """Obtiene todos los parámetros actuales de la interfaz."""
        return {
            'T0': self.spin_T0.value(),
            'Tm': self.spin_Tm.value(),
            'k': self.spin_k.value(),
            'volumen': self.spin_volumen.value(),
            'tiempo_max': self.spin_tiempo.value(),
            'liquido': self.combo_liquido.currentData(),
            'recipiente': self.combo_recipiente.currentData()
        }
    
    def mostrar_instrucciones(self):
        """Muestra instrucciones iniciales en el panel de resultados."""
        instrucciones = """
╔════════════════════════════════════════════════════════════════════════╗
║         SIMULADOR DE LA LEY DE ENFRIAMIENTO DE NEWTON                  ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                         ║
║  INSTRUCCIONES DE USO:                                                  ║
║                                                                         ║
║  1. Configure los parámetros físicos (T₀, Tm, k, volumen)              ║
║                                                                         ║
║  2. Seleccione el tipo de líquido y recipiente                          ║
║                                                                         ║
║  3. Use "Calcular k Automáticamente" para obtener un k realista        ║
║                                                                         ║
║  4. Presione "Simular Enfriamiento" para ver la gráfica                 ║
║                                                                         ║
║  5. Explore las otras funciones:                                        ║
║     • Resolver EDO numéricamente                                        ║
║     • Comparar diferentes líquidos                                      ║
║     • Ajustar k a partir de datos experimentales                        ║
║     • Exportar resultados en CSV, PNG o JSON                            ║
║                                                                         ║
║  La ecuación modelada es: dT/dt = -k(T - Tm)                           ║
║  Con solución: T(t) = Tm + (T₀ - Tm)e^(-kt)                            ║
║                                                                         ║
╚════════════════════════════════════════════════════════════════════════╝
"""
        self.texto_resultados.setText(instrucciones)
    
    def simular_enfriamiento(self):
        """Ejecuta la simulación de enfriamiento y muestra la gráfica."""
        params = self.obtener_parametros()
        
        # Generamos los datos
        t = np.linspace(0, params['tiempo_max'], 200)
        T = solucion_analitica(t, params['T0'], params['Tm'], params['k'])
        
        # Graficamos
        self.grafica.graficar_enfriamiento(
            t, T, params['T0'], params['Tm'], params['k'],
            titulo=f"Enfriamiento de {LIQUIDOS[params['liquido']].nombre}"
        )
        
        # Mostramos estadísticas
        vida_media = calcular_vida_media(params['k'])
        tau = 1 / params['k']
        
        # Tiempo para alcanzar ciertas temperaturas
        T_obj_90 = params['Tm'] + 0.1 * (params['T0'] - params['Tm'])  # 90% del enfriamiento
        t_90 = calcular_tiempo_enfriamiento(params['T0'], params['Tm'], params['k'], T_obj_90)
        
        info_sistema = obtener_info_sistema(
            params['liquido'], params['recipiente'], params['volumen']
        )
        
        estadisticas = f"""
{info_sistema}

╔════════════════════════════════════════════════════════════════╗
║                    RESULTADOS DE LA SIMULACIÓN                  ║
╠════════════════════════════════════════════════════════════════╣
║  Tiempo de vida media (t½):         {vida_media:.2f} minutos               ║
║  Constante de tiempo (τ = 1/k):     {tau:.2f} minutos                 ║
║  Tiempo para 90% enfriamiento:      {t_90:.2f} minutos                ║
║                                                                  ║
║  Temperatura al final ({params['tiempo_max']} min):       {T[-1]:.2f} °C                    ║
║  Diferencia con ambiente:           {T[-1] - params['Tm']:.2f} °C                    ║
╚════════════════════════════════════════════════════════════════╝
"""
        self.texto_resultados.setText(estadisticas)
    
    def resolver_edo_numerica(self):
        """Resuelve la EDO numéricamente y muestra los resultados."""
        params = self.obtener_parametros()
        
        # Solución numérica
        t, T_num = solucion_numerica(
            params['T0'], params['Tm'], params['k'],
            t_span=(0, params['tiempo_max']),
            n_puntos=200,
            metodo='RK45'
        )
        
        # Graficamos
        self.grafica.graficar_enfriamiento(
            t, T_num, params['T0'], params['Tm'], params['k'],
            titulo="Solución Numérica (Runge-Kutta 4/5)"
        )
        
        # Calculamos también la solución analítica para comparar
        T_ana = solucion_analitica(t, params['T0'], params['Tm'], params['k'])
        error_max = np.max(np.abs(T_ana - T_num))
        error_medio = np.mean(np.abs(T_ana - T_num))
        
        resultado = f"""
╔════════════════════════════════════════════════════════════════╗
║              SOLUCIÓN NUMÉRICA DE LA EDO                        ║
╠════════════════════════════════════════════════════════════════╣
║  Método utilizado:                  Runge-Kutta 4(5)            ║
║  Número de puntos evaluados:        200                         ║
║  Intervalo de tiempo:               [0, {params['tiempo_max']}] minutos          ║
╠════════════════════════════════════════════════════════════════╣
║                    COMPARACIÓN CON SOLUCIÓN ANALÍTICA           ║
╠════════════════════════════════════════════════════════════════╣
║  Error máximo:                      {error_max:.2e} °C               ║
║  Error medio:                       {error_medio:.2e} °C               ║
║                                                                  ║
║  El método RK45 es muy preciso para este tipo de EDO.           ║
║  Los errores son del orden de la precisión numérica.            ║
╚════════════════════════════════════════════════════════════════╝
"""
        self.texto_resultados.setText(resultado)
    
    def comparar_liquidos_graficamente(self):
        """Compara el enfriamiento de todos los líquidos disponibles."""
        params = self.obtener_parametros()
        
        # Obtenemos las curvas para todos los líquidos
        resultados = comparar_liquidos(
            params['recipiente'], params['volumen'],
            params['T0'], params['Tm'],
            tiempo_max=params['tiempo_max']
        )
        
        # Graficamos
        self.grafica.graficar_comparacion_liquidos(
            resultados, params['T0'], params['Tm'], params['recipiente']
        )
        
        # Generamos tabla comparativa
        texto = f"""
╔════════════════════════════════════════════════════════════════════════╗
║                    COMPARACIÓN DE LÍQUIDOS                              ║
║                    Recipiente: {RECIPIENTES[params['recipiente']].nombre:^28}          ║
╠════════════════════════════════════════════════════════════════════════╣
║  Líquido          │  k efectivo   │  Vida media   │  T final ({params['tiempo_max']} min) ║
╠═══════════════════╪═══════════════╪═══════════════╪════════════════════╣
"""
        for liquido, (t, T, k) in resultados.items():
            nombre = LIQUIDOS[liquido].nombre
            vida_media = calcular_vida_media(k)
            T_final = T[-1]
            texto += f"║  {nombre:<16}│  {k:.4f}       │  {vida_media:>6.1f} min  │  {T_final:>6.2f} °C          ║\n"
        
        texto += "╚════════════════════════════════════════════════════════════════════════╝"
        
        self.texto_resultados.setText(texto)
    
    def comparar_modelos(self):
        """Compara la solución analítica con la numérica."""
        params = self.obtener_parametros()
        
        t = np.linspace(0, params['tiempo_max'], 200)
        T_ana, T_num, diferencia = calcular_diferencia_modelos(
            t, params['T0'], params['Tm'], params['k']
        )
        
        self.grafica.graficar_comparacion_modelos(
            t, T_ana, T_num, diferencia, params['k']
        )
        
        resultado = f"""
╔════════════════════════════════════════════════════════════════╗
║         COMPARACIÓN: SOLUCIÓN ANALÍTICA vs NUMÉRICA            ║
╠════════════════════════════════════════════════════════════════╣
║  Error máximo:      {np.max(diferencia):.2e} °C                          ║
║  Error medio:       {np.mean(diferencia):.2e} °C                          ║
║  Error mínimo:      {np.min(diferencia):.2e} °C                          ║
╠════════════════════════════════════════════════════════════════╣
║  NOTA: El error es extremadamente pequeño porque la EDO        ║
║  de la Ley de Newton es "bien condicionada" y el método        ║
║  Runge-Kutta 4/5 es muy preciso para este tipo de problemas.   ║
╚════════════════════════════════════════════════════════════════╝
"""
        self.texto_resultados.setText(resultado)
    
    def ajustar_datos(self):
        """Ajusta el modelo a datos experimentales ingresados."""
        texto_datos = self.texto_datos.toPlainText()
        
        if not texto_datos.strip():
            QMessageBox.warning(self, "Sin datos", 
                              "Por favor ingrese datos experimentales.")
            return
        
        try:
            # Parseamos los datos
            tiempos, temperaturas = parsear_datos_texto(texto_datos)
            
            # Validamos
            t, T, mensaje = validar_datos_experimentales(tiempos, temperaturas)
            
            if t is None:
                QMessageBox.warning(self, "Error en datos", mensaje)
                return
            
            # Usamos Tm de la interfaz
            Tm = self.spin_Tm.value()
            
            # Ajustamos
            resultado = ajustar_k_regresion_lineal(t, T, Tm)
            
            # Actualizamos k en la interfaz
            self.spin_k.setValue(resultado['k'])
            self.slider_k.setValue(int(resultado['k'] * 1000))
            
            # Graficamos
            self.grafica.graficar_ajuste(resultado, mostrar_log=True)
            
            # Mostramos reporte
            reporte = generar_reporte_ajuste(resultado)
            if mensaje:
                reporte = f"NOTA: {mensaje}\n\n" + reporte
            
            self.texto_resultados.setText(reporte)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al procesar datos:\n{str(e)}")
    
    def exportar_csv(self):
        """Exporta los datos de la simulación a un archivo CSV."""
        params = self.obtener_parametros()
        
        # Generamos datos
        t = np.linspace(0, params['tiempo_max'], 100)
        datos = generar_tabla_datos(t, params['T0'], params['Tm'], params['k'])
        
        # Creamos DataFrame
        df = pd.DataFrame({
            'Tiempo (min)': datos['tiempo'],
            'Temperatura (°C)': datos['temperatura'],
            'ΔT = T - Tm (°C)': datos['delta_T'],
            'ln(ΔT)': datos['ln_delta_T'],
            'dT/dt (°C/min)': datos['dT_dt']
        })
        
        # Diálogo para guardar
        ruta, _ = QFileDialog.getSaveFileName(
            self, "Guardar CSV", 
            f"enfriamiento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV Files (*.csv)"
        )
        
        if ruta:
            df.to_csv(ruta, index=False)
            QMessageBox.information(self, "Éxito", 
                                   f"Datos exportados correctamente a:\n{ruta}")
    
    def guardar_grafica(self):
        """Guarda la gráfica actual como imagen PNG."""
        ruta, _ = QFileDialog.getSaveFileName(
            self, "Guardar Gráfica", 
            f"grafica_enfriamiento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            "PNG Files (*.png)"
        )
        
        if ruta:
            self.grafica.guardar_grafica(ruta)
            QMessageBox.information(self, "Éxito", 
                                   f"Gráfica guardada correctamente en:\n{ruta}")
    
    def exportar_json(self):
        """Exporta los parámetros del experimento a JSON."""
        params = self.obtener_parametros()
        
        # Agregamos información adicional
        params['liquido_nombre'] = LIQUIDOS[params['liquido']].nombre
        params['recipiente_nombre'] = RECIPIENTES[params['recipiente']].nombre
        params['fecha'] = datetime.now().isoformat()
        params['vida_media'] = calcular_vida_media(params['k'])
        params['constante_tiempo'] = 1 / params['k']
        
        # Calculamos k efectivo
        k_eff, _ = calcular_k_efectivo(
            params['liquido'], params['recipiente'], params['volumen']
        )
        params['k_efectivo_calculado'] = k_eff
        
        # Diálogo para guardar
        ruta, _ = QFileDialog.getSaveFileName(
            self, "Guardar JSON", 
            f"parametros_experimento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json)"
        )
        
        if ruta:
            with open(ruta, 'w', encoding='utf-8') as f:
                json.dump(params, f, indent=4, ensure_ascii=False)
            QMessageBox.information(self, "Éxito", 
                                   f"Parámetros exportados correctamente a:\n{ruta}")


def iniciar_aplicacion():
    """Función para iniciar la aplicación PyQt5."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Estilo moderno multiplataforma
    
    # Configuramos la fuente por defecto
    fuente = QFont("Segoe UI", 10)
    app.setFont(fuente)
    
    ventana = VentanaPrincipal()
    ventana.show()
    
    return app.exec_()


if __name__ == "__main__":
    iniciar_aplicacion()
