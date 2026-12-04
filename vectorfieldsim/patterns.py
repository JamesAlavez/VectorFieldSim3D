"""PDF imprimible tamaño carta: tablero de calibración y marcadores ArUco M1–M4."""
from pathlib import Path
import tempfile

import cv2
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from . import config


def make_printables(path="patrones_calibracion.pdf"):
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    W, H = landscape(letter)

    # Página 1: tablero de 10 × 7 cuadros (9 × 6 esquinas internas) de 25 mm
    sq = config.CHESS_SQUARE * 1000 * mm
    cols, rows = config.CHESS_INNER[0] + 1, config.CHESS_INNER[1] + 1
    x0 = (W - cols * sq) / 2
    y0 = (H - rows * sq) / 2
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                c.rect(x0 + j * sq, y0 + i * sq, sq, sq, stroke=0, fill=1)
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, 12 * mm, "VectorFieldSim 3D · Tablero 9 × 6 esquinas internas · "
                 "cuadros de 25.0 mm · imprimir al 100 % y pegar sobre superficie rígida")
    c.drawString(20 * mm, 7 * mm, "Comprueba con una regla: 10 cuadros = 250 mm")
    c.showPage()

    # Página 2: los cuatro marcadores de 50 mm con su zona blanca
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    side = config.MARKER_SIZE * 1000 * mm
    labels = ["M1 (0, 0)", "M2 (1.00, 0)", "M3 (1.00, 0.56)", "M4 (0, 0.56)"]
    tmp = Path(tempfile.mkdtemp())
    for k, (mid, lab) in enumerate(zip(config.MARKER_IDS, labels)):
        img = cv2.aruco.generateImageMarker(d, mid, 600)
        f = tmp / f"m{mid}.png"
        cv2.imwrite(str(f), img)
        x = 65 * mm + (k % 2) * 110 * mm
        y = H - 75 * mm - (k // 2) * 88 * mm
        c.setDash(2, 3)
        c.rect(x - 12 * mm, y - 12 * mm, side + 24 * mm, side + 24 * mm)      # línea de corte
        c.setDash()
        c.drawImage(str(f), x, y, side, side)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(x, y - 18 * mm, f"{lab} · ID {mid}")
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, 12 * mm, "Pega cada marcador con su CENTRO en la esquina indicada del "
                 "plano (origen M1 abajo a la izquierda), orientado como en esta hoja. Lado: 50 mm.")
    c.showPage()
    c.save()
    return path
