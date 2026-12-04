<div align="center">

# VectorFieldSim 3D

**Visión artificial aplicada al cálculo vectorial**

Sigue una pelota con una cámara web, convierte su posición a metros y calcula en tiempo real los vectores
**posición r(t)**, **velocidad v(t)** y **aceleración a(t)**. También simula campos de fuerza y compara lo medido con la teoría.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![Interfaz](https://img.shields.io/badge/GUI-Tkinter%20%2B%20Matplotlib-1f6feb)
![Pruebas](https://img.shields.io/badge/pruebas-39%20pasan-3fb950)
![Licencia](https://img.shields.io/badge/licencia-MIT-lightgrey)

<img src="docs/img/principal_video.png" alt="Interfaz principal siguiendo el péndulo real" width="900">

<sub>Interfaz principal con el video real del péndulo (<code>ejemplos/prueba2.mp4</code>): trayectoria, vectores v (verde) y a (rojo) y telemetría.</sub>

</div>

---

## Descripción

VectorFieldSim 3D captura con una cámara web el movimiento de una pelota de color (caída libre con rebotes y
oscilación de un péndulo). En cada cuadro detecta la pelota por su color y, gracias a la calibración de la cámara
y del plano de la pared, convierte su posición en píxeles a un vector **r(t)** en metros. Derivando r(t) obtiene
**v(t)** y **a(t)**, los dibuja sobre el video y registra todo en un CSV para compararlo con la teoría (valor de
*g*, periodo del péndulo, error RMSE). Incluye un modo de **simulación** con campos vectoriales (viento constante,
remolino, fuente y cizalladura) en el que se calculan la fuerza **F(r)**, la divergencia **∇·F** y el rotacional **∇×F**.

> Proyecto de la asignatura **Cálculo Vectorial (ACF-0904)** · Ingeniería en Sistemas Computacionales ·
> Instituto Tecnológico de Tuxtepec (TecNM) · Equipo 8, grupo A · agosto–diciembre 2026.

## Características

- **Seguimiento por color** con OpenCV (HSV + contornos + circularidad) y ventana de búsqueda predicha por el filtro.
- **Calibración completa**: lente (tablero de ajedrez 9 × 6), plano de pruebas (4 marcadores ArUco) y color del objeto con un clic.
- **Asistente de calibración** con ventana propia: captura automática de vistas, cobertura de zonas e inclinaciones y resumen final.
- **Tres formas de convertir píxeles a metros**: intersección del rayo con el plano (principal), homografía y modo 3D por tamaño aparente (Z = f·D/d).
- **Tres métodos para v y a**: filtro de Kalman en tiempo real, polinomio local de Savitzky–Golay y diferencias finitas.
- **Tres fuentes de datos**: cámara en vivo, video grabado (se reproduce a su velocidad real) y simulación.
- **Simulación de campos de fuerza** con integración de Verlet, cámara virtual y trayectoria teórica para comparar.
- **Interfaz oscura** con video anotado, curva 3D de r(t), telemetría de vectores, ∇·F y ∇×F, y atajos de teclado.
- **Registro y exportación** a CSV de cada cuadro (t, u, v, d, r, v, a, teoría, medición cruda, tiempo de proceso) y de la curva 3D en PNG.
- **Línea de comandos** para calibrar, grabar, rastrear sin interfaz, hacer la prueba estática y generar los patrones imprimibles.
- **39 pruebas unitarias** (campos, integrador, cinemática, calibración, visión, reinicio de video y simulación).

## Capturas

| Simulación (campo constante, cámara virtual) | Asistente de calibración · paso de color |
| :---: | :---: |
| <img src="docs/img/simulacion.png" width="440"> | <img src="docs/img/asistente_color.png" width="440"> |

Resultados con los videos reales de `ejemplos/`:

<img src="docs/img/prueba2_pendulo.png" alt="Péndulo: centros detectados y x(t) con coseno ajustado" width="900">

<img src="docs/img/prueba1_trayectoria.png" alt="Rebote: centros detectados y parábolas por tramo" width="900">

## Requisitos

**Software**

- Python **3.10 o posterior** (probado con 3.14 en Windows 11 y 3.13 en Linux).
- Paquetes de [`requirements.txt`](requirements.txt): `opencv-contrib-python`, `numpy`, `scipy`, `matplotlib`, `pillow`, `reportlab`, `pytest`.
- Tkinter: viene con Python en Windows y macOS; en Linux se instala con `sudo apt install python3-tk`.
- Opcional: `pyvista` para ver el campo de fuerza en 3D (menú **Campo**).

**Hardware (solo para pruebas con cámara real)**

- Cámara web UVC de 1280 × 720 a 30 fps (se recomienda MJPG).
- Pelota de color liso (el equipo usó una de 4.775 cm de diámetro).
- Tablero 9 × 6 y marcadores M1–M4 impresos al 100 % desde [`docs/patrones_calibracion.pdf`](docs/patrones_calibracion.pdf).
- Pared o superficie plana con buena iluminación; cámara a ~1 m del plano.

> Sin cámara también funciona: el modo **Simulación** y los videos de `ejemplos/` bastan para probar todo el programa.

## Instalación

```bash
git clone https://github.com/JamesAlavez/VectorFieldSim3D.git
cd VectorFieldSim3D
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Uso rápido

**1. Simulación (sin cámara).** Abre la interfaz, elige **Simulación** y pulsa **▶ Iniciar**; la cámara virtual se
calibra sola en unos segundos. Mueve los deslizadores de viento, dirección, gravedad y masa, o cambia el tipo de campo.

```bash
python -m vectorfieldsim
```

**2. Videos de ejemplo (pruebas reales del equipo).**

```bash
python -m vectorfieldsim gui --calibracion ejemplos/calibration_ejemplo.json
```

En la interfaz elige **Video** y abre `ejemplos/prueba2.mp4` (péndulo) o `ejemplos/prueba1.mp4` (rebote).
Sin interfaz, el mismo análisis se guarda en CSV:

```bash
python -m vectorfieldsim rastrear --ruta ejemplos/prueba2.mp4 --calibracion ejemplos/calibration_ejemplo.json --csv resultados/rastreo.csv
```

**3. Cámara real.**

1. `python -m vectorfieldsim patrones` e imprime el PDF al 100 %. Pega el tablero en un cartón rígido y los marcadores en las esquinas del plano.
2. `python -m vectorfieldsim calibrar` (o el botón **◎ Calibrar** de la interfaz) y sigue las pestañas **Cámara → Lente → Plano → Color → Guardar**.
3. `python -m vectorfieldsim`, fuente **Cámara**, **▶ Iniciar**.

**Atajos:** `Espacio` iniciar/pausar · `R` reiniciar · `Ctrl+O` abrir video · `Ctrl+E` exportar.

### Comandos

| Comando | Qué hace |
| --- | --- |
| `python -m vectorfieldsim` | Abre la interfaz gráfica |
| `python -m vectorfieldsim calibrar` | Asistente de calibración: cámara, lente, plano y color |
| `python -m vectorfieldsim camaras [--ver]` | Lista las cámaras, sus resoluciones y fps |
| `python -m vectorfieldsim patrones` | PDF imprimible: tablero 9 × 6 y marcadores M1–M4 |
| `python -m vectorfieldsim calibrar-camara` | Calibración de la lente con el tablero (ESPACIO captura, C calcula) |
| `python -m vectorfieldsim calibrar-plano` | Calibración del plano con los 4 marcadores |
| `python -m vectorfieldsim calibrar-tamano` | Corrección del diámetro aparente (modo 3D) |
| `python -m vectorfieldsim grabar --segundos 10` | Graba un video (y sus tiempos reales) para repetir pruebas |
| `python -m vectorfieldsim rastrear [--ruta video.mp4]` | Seguimiento sin interfaz; guarda el CSV |
| `python -m vectorfieldsim estatica` | Prueba estática: pelota quieta en 9 puntos medidos con regla |
| `python -m vectorfieldsim experimentos` | Pruebas del Entregable 4 en modo simulación |
| `python -m pytest -q` | Pruebas unitarias |

Los comandos con cámara aceptan `--camara N`, `--resolucion ANCHOxALTO`, `--sistema {auto,dshow,msmf}` y `--ajuste SEGUNDOS`.

## Cómo funciona

```mermaid
flowchart LR
    A[Fuente<br/>cámara · video · simulación] --> B[Detección por color<br/>HSV + contornos]
    B --> C[Píxeles → metros<br/>lente + plano calibrados]
    C --> D[Cinemática<br/>Kalman · Savitzky–Golay]
    D --> E[r · v · a]
    E --> F[Video anotado<br/>curva 3D · telemetría]
    E --> G[Registro CSV<br/>comparación con la teoría]
    H[Campo de fuerza F r<br/>∇·F · ∇×F] --> I[Motor de simulación<br/>Verlet + cámara virtual] --> A
```

1. **Detección.** Cada cuadro se convierte a HSV y se segmenta por el rango de color tomado en el asistente; se elige el contorno más circular dentro de una ventana centrada en la posición predicha.
2. **Píxeles → metros.** Se corrige la distorsión de la lente y se traza el rayo de la cámara que pasa por el centro de la pelota; su intersección con el plano de la pared (z = radio de la pelota) da r = (x, y, z). En modo 3D la profundidad sale del tamaño aparente: *Z = f·D / d*.
3. **Cinemática.** v = dr/dt y a = d²r/dt². En vivo se usa un filtro de Kalman de aceleración constante; para el análisis, un polinomio local de Savitzky–Golay sobre los tiempos reales de cada cuadro.
4. **Teoría.** En simulación se conoce la trayectoria exacta (y se calcula el RMSE); con datos reales se compara contra *g* y el periodo del péndulo *T = 2π√(L/g)·(1 + θ₀²/16 + 11θ₀⁴/3072)*.

## Resultados principales

| Prueba | Medido | Referencia |
| --- | --- | --- |
| Calibración de la lente (17 vistas) | f = 1708.8 px (fijada con la distancia medida), RMS 0.70 px | RMS de 0.49–0.73 px en todas las pruebas; ver E4 §3.2 |
| Calibración del plano (4 marcadores) | 0.88 mm RMS · 1.47 mm máx. | criterio < 2 mm |
| Periodo del péndulo (L = 0.595 m, θ₀ ≈ 38°) | T = 1.597 s | teórico 1.594 s (+0.2 %) |
| *g* a partir del péndulo | 9.74 ± 0.17 m/s² | 9.78 m/s² en Tuxtepec (−0.4 %) |
| Simulación (posición) | RMSE ≈ 0.3 mm | trayectoria exacta |

El análisis completo (tablas, matriz de errores, comparación de métodos de derivación y pendientes) está en la
[memoria técnica del Entregable 4](docs/04_Entregable4_Desarrollo.pdf).

## Estructura del repositorio

```
VectorFieldSim3D/
├── vectorfieldsim/          código fuente (paquete de Python)
│   ├── gui.py               interfaz principal (paneles A–D)
│   ├── theme.py             tema visual oscuro y escalado para pantallas HiDPI
│   ├── calib_wizard.py      asistente de calibración (ventana)
│   ├── calib_session.py     lógica del asistente (sin interfaz, probada)
│   ├── calibration.py       lente, plano, píxeles → metros
│   ├── vision.py            segmentación por color y detección
│   ├── pipeline.py          procesamiento completo de un cuadro
│   ├── kinematics.py        Kalman, Savitzky–Golay, diferencias finitas
│   ├── fields.py            campos vectoriales, ∇·F y ∇×F
│   ├── sim_engine.py        motor de simulación (Verlet)
│   ├── virtual_camera.py    cámara virtual para la simulación
│   ├── sources.py           cámara, video y simulación
│   ├── app_controller.py    hilos, colas, inicio/pausa/reinicio
│   ├── logger.py            registro CSV y métricas
│   ├── static_test.py       prueba estática
│   ├── experiments.py       pruebas del Entregable 4 (simulación)
│   ├── patterns.py          PDF de patrones de calibración
│   ├── config.py            parámetros globales
│   └── main.py              línea de comandos
├── tests/                   pruebas unitarias (pytest)
├── ejemplos/                videos reales, tiempos, calibración y vistas del tablero
├── resultados/              CSV y figuras de las pruebas reales y simuladas
└── docs/                    memorias técnicas (PDF), patrones imprimibles y capturas
```

## Documentación

| Documento | Contenido |
| --- | --- |
| [Propuesta](docs/01_Propuesta_VectorFieldSim3D.pdf) | Introducción, objetivos y alcance |
| [Entregable 3 · Diseño](docs/03_Entregable3_Diseno.pdf) | Arquitectura, modelos matemáticos, calibración y diseño de la interfaz |
| [Entregable 4 · Desarrollo](docs/04_Entregable4_Desarrollo.pdf) | Implementación, pruebas reales, resultados y validación en simulación |
| [Patrones de calibración](docs/patrones_calibracion.pdf) | Tablero 9 × 6 y marcadores ArUco M1–M4 para imprimir |

## Pruebas

```bash
python -m pytest -q
```

Cubren divergencia y rotacional analíticos contra numéricos, el integrador de Verlet, las derivadas, la calibración
con la cámara virtual, la detección de objetos claros y oscuros, la prueba estática y el reinicio del video y de la
simulación. El flujo de GitHub Actions (`.github/workflows/pruebas.yml`) las ejecuta en cada *push*.

## Limitaciones conocidas

- La prueba estática de 9 puntos con la cámara real sigue pendiente (el comando `estatica` ya está listo).
- Algunas cámaras repiten cuadros; con diferencias finitas eso produce picos en *a*. Para el análisis se recomienda Savitzky–Golay.
- El modo 3D por tamaño aparente es experimental: su precisión depende de la corrección del diámetro.

## Equipo

Equipo 8 · Cálculo Vectorial (ACF-0904) · Docente: Rodrigo Compañ Sarmiento

- Colorado Juan Karol Eduardo
- Perez Padilla Jose Maria
- Ortiz Felipe Jesus Eduardo
- Santos Isidro Ricardo Seydel
- Ortiz Alavez Jesus
- Soto Muñoz Ariela Ashira

## Licencia

Distribuido bajo la licencia [MIT](LICENSE).
