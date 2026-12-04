"""Parámetros globales de VectorFieldSim 3D.

Sistema de coordenadas del mundo (Entregable 3, sección 6.3):
    X  hacia la derecha a lo largo del plano de pruebas
    Y  hacia arriba (la gravedad apunta a -Y)
    Z  saliendo del plano, hacia la cámara
El plano de pruebas es z = 0 y su esquina inferior izquierda (marcador M1) es el origen.
Todas las magnitudes están en el Sistema Internacional (m, s, kg, N).
"""
from dataclasses import dataclass, field
import numpy as np

# --- Captura -------------------------------------------------------------
FRAME_W = 1280                # resolución de referencia (simulación y mínimo del proyecto)
FRAME_H = 720
# Resolución que se pide a la cámara real. Se cambia aquí o con --resolucion 1920x1080.
# Una 2K entrega 2560 × 1440; si la cámara no la admite, usa la más cercana que tenga.
CAMERA_RESOLUTION = (2560, 1440)
RESOLUCIONES_COMUNES = [(3840, 2160), (2560, 1440), (1920, 1080), (1280, 720),
                        (960, 540), (800, 600), (640, 480)]
# Sistema de captura en Windows: "auto" prueba DirectShow y, si no da MJPG,
# Media Foundation; también "dshow" o "msmf" para forzar uno.
CAMERA_BACKEND = "auto"
# Segundos que la cámara necesita para ajustar exposición y enfoque al abrirse
# (medido por el equipo: unos 5 s). Los cuadros de ese lapso se descartan.
CAMERA_WARMUP_S = 5.0
# Después del ajuste se fijan exposición, enfoque y balance de blancos para que no
# cambien a mitad de una prueba (si la cámara no lo permite, se dejan en automático).
CAMERA_LOCK_SETTINGS = True
FPS = 30.0
EXPOSURE_S = 1 / 500          # exposición manual recomendada

# --- Espacio de pruebas -------------------------------------------------
PLANE_W = 1.00                # m (ancho del plano)
PLANE_H = 0.56                # m (alto del plano)
DOMAIN_DEPTH = 0.20           # m (profundidad útil frente al plano)
# Ajuste del Entregable 4: el diseño fijaba 0.83 m, pero a esa distancia la
# imagen abarca justo 1.00 m y los marcadores de las esquinas quedan cortados.
# A 1.05 m la imagen abarca 1.26 × 0.71 m y los cuatro marcadores caben aun
# con 1° de desalineación de la cámara (0.99 mm por píxel; la pelota mide unos 41 px).
CAMERA_DISTANCE = 1.05        # m (cámara-plano)
MARKER_SIZE = 0.05            # m (lado de cada marcador ArUco)
ARUCO_DICT = "DICT_4X4_50"
MARKER_IDS = (0, 1, 2, 3)     # M1 (0,0), M2 (W,0), M3 (W,H), M4 (0,H)

# --- Objeto rastreable --------------------------------------------------
BALL_DIAMETER = 0.040         # m
BALL_MASS = 0.0027            # kg (pelota de tenis de mesa)

# --- Tablero de calibración ---------------------------------------------
CHESS_INNER = (9, 6)          # esquinas internas (columnas, filas)
CHESS_SQUARE = 0.025          # m

# --- Criterios de aceptación (Entregable 3) ------------------------------
MAX_RMS_INTRINSIC_PX = 0.5
MAX_PLANE_ERROR_M = 0.002

# --- Segmentación (Tabla 5 del Entregable 3, escala OpenCV) -------------
HSV_RANGES = {
    # medida en el video del equipo (23 nov): H 18-24, S 156-228, V 93-151 con poca luz
    "amarilla": ((15, 120, 70), (32, 255, 255)),
    "naranja": ((5, 150, 150), (20, 255, 255)),
    "amarillo": ((20, 100, 150), (35, 255, 255)),
    "verde": ((40, 100, 100), (80, 255, 255)),
}
BALL_COLOR = "amarilla"       # clave de HSV_RANGES que usa el rastreador
MIN_AREA_PX = 150             # a 1280 px de ancho; se escalan con la resolución
MAX_AREA_PX = 8000
MIN_CIRCULARITY = 0.70
MAX_LOST_FRAMES = 5

# --- Simulación ---------------------------------------------------------
SIM_DT = 1 / 120              # s, paso fijo de integración
G_STANDARD = 9.81             # m/s²


@dataclass
class KalmanParams:
    """Ruido del filtro de Kalman de aceleración constante (por eje)."""
    jerk_psd: float = 20.0           # densidad espectral del jerk (m²/s⁵); ajustada con ruido de 1 px
    meas_sigma: float = 0.0008       # m (≈ 1 px sobre el plano)
    init_pos_sigma: float = 0.002    # m
    init_vel_sigma: float = 3.0      # m/s
    init_acc_sigma: float = 15.0     # m/s²


@dataclass
class TrackerParams:
    hsv_low: tuple = HSV_RANGES[BALL_COLOR][0]
    hsv_high: tuple = HSV_RANGES[BALL_COLOR][1]
    min_area: int = MIN_AREA_PX
    max_area: int = MAX_AREA_PX
    min_circularity: float = MIN_CIRCULARITY
    kernel_size: int = 5
    blur_size: int = 5

    @classmethod
    def for_color(cls, name):
        """Parámetros con el rango HSV de un color de HSV_RANGES."""
        lo, hi = HSV_RANGES[name]
        return cls(hsv_low=lo, hsv_high=hi)


# La cámara virtual dibuja una pelota naranja: la simulación usa ese rango
SIM_BALL_COLOR = "naranja"


def world_plane_corners(w=None, h=None):
    """Coordenadas (m) de los centros de los marcadores M1..M4 sobre z = 0.

    w y h son las distancias entre centros medidas en el banco (por defecto,
    PLANE_W y PLANE_H); el asistente de calibración las guarda en calibration.json.
    """
    w = PLANE_W if w is None else w
    h = PLANE_H if h is None else h
    return np.array([[0.0, 0.0, 0.0],
                     [w, 0.0, 0.0],
                     [w, h, 0.0],
                     [0.0, h, 0.0]], dtype=np.float64)
