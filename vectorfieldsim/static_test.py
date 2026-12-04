"""Prueba estática: la pelota quieta en puntos medidos con regla sobre el plano.

Compara la posición que calcula el programa con la medida a mano y da el RMSE,
que es la fila «RMSE de la prueba estática» de la Tabla 15 (criterio: < 2 mm).

Coordenadas: origen en el centro de M1 (abajo a la izquierda), x hacia M2 y
y hacia M4, en metros, medidas sobre la pared hasta el CENTRO de la pelota.
"""
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

CRITERIO_MM = 2.0


def default_points(w, h, fractions=(0.2, 0.5, 0.8)):
    """Rejilla de 3 × 3 puntos dentro del plano, redondeada al centímetro."""
    xs = [round(w * f, 2) for f in fractions]
    ys = [round(h * f, 2) for f in fractions]
    return [(x, y) for y in ys for x in xs]          # de abajo hacia arriba


def parse_points(text):
    """'0.15,0.10; 0.38,0.21' -> [(0.15, 0.10), (0.38, 0.21)]"""
    pts = []
    for part in text.replace(" ", "").split(";"):
        if part:
            x, y = part.split(",")
            pts.append((float(x), float(y)))
    if not pts:
        raise ValueError("No hay puntos")
    return pts


@dataclass
class PointResult:
    x_ref: float
    y_ref: float
    x_med: float
    y_med: float
    std_mm: float      # dispersión de los cuadros promediados
    n: int             # cuadros con detección

    @property
    def err_mm(self):
        return 1000 * float(np.hypot(self.x_med - self.x_ref, self.y_med - self.y_ref))


def measure_point(cal, tracker, frames, ref, mode="plano"):
    """Mediana de la posición medida en varios cuadros con la pelota quieta."""
    xy = []
    for f in frames:
        det = tracker.detect(f)
        if det is None:
            continue
        r = cal.px_to_world(det.u, det.v, mode=mode)
        xy.append(r[:2])
    if not xy:
        return None
    xy = np.array(xy)
    med = np.median(xy, axis=0)
    spread = float(np.sqrt(np.mean(np.sum((xy - med) ** 2, axis=1))) * 1000)
    return PointResult(ref[0], ref[1], float(med[0]), float(med[1]), spread, len(xy))


def summarize(results):
    errs = np.array([r.err_mm for r in results])
    ex = np.array([(r.x_med - r.x_ref) * 1000 for r in results])
    ey = np.array([(r.y_med - r.y_ref) * 1000 for r in results])
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    return dict(puntos=len(results), rmse_mm=rmse, max_mm=float(errs.max()),
                sesgo_x_mm=float(ex.mean()), sesgo_y_mm=float(ey.mean()),
                cumple=rmse < CRITERIO_MM)


def save_csv(path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["punto", "x_ref_m", "y_ref_m", "x_med_m", "y_med_m", "error_mm",
                    "dispersion_mm", "cuadros"])
        for k, r in enumerate(results, 1):
            w.writerow([k, f"{r.x_ref:.4f}", f"{r.y_ref:.4f}", f"{r.x_med:.4f}", f"{r.y_med:.4f}",
                        f"{r.err_mm:.2f}", f"{r.std_mm:.2f}", r.n])
    return path
