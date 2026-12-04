"""Lógica del asistente de calibración (sin interfaz, para poder probarla).

Pasos:
    1. Lente: vistas del tablero con control de variedad (posición, tamaño e
       inclinación) y captura automática cuando el tablero está quieto.
    2. Plano: marcadores M1–M4 con las distancias medidas en el banco.
    3. Color: el rango HSV del objeto se toma con un clic (o un rectángulo).
    4. Tamaño (opcional): corrección del diámetro aparente para el modo 3D.
    5. Guardar todo en calibration.json.
"""
from dataclasses import dataclass
import numpy as np
import cv2

from . import config
from .calibration import Calibration
from .config import TrackerParams
from .vision import ColorTracker, ideal_diameter
from .virtual_camera import chessboard_object_points

VERDE = (60, 200, 60)
AMARILLO = (0, 220, 255)
ROJO = (60, 60, 230)
BLANCO = (255, 255, 255)

# requisitos para aceptar el conjunto de vistas del tablero
MIN_VISTAS = 15
CELDAS_OBLIGATORIAS = {0, 2, 4, 6, 8}   # las 4 esquinas y el centro de la imagen (3 × 3)
MIN_INCLINACIONES = 5   # todas: frente, izquierda, derecha, arriba y abajo
INCLINACION_GRADOS = 12


def board_flatness_px(corners, inner=config.CHESS_INNER):
    """Qué tanto se aparta el tablero de un plano (px RMS).

    Un tablero plano se ve como una homografía de la cuadrícula ideal (salvo la
    distorsión de la lente, que aquí aporta ~1 % del lado de un cuadro). Una hoja
    doblada 4-5 mm ya da más de 3 % del lado de un cuadro y arruina la calibración.
    """
    p = np.asarray(corners, np.float32).reshape(-1, 2)
    o = np.array([[i, j] for j in range(inner[1]) for i in range(inner[0])], np.float32)
    Hm, _ = cv2.findHomography(o, p, 0)
    if Hm is None:
        return 0.0
    q = cv2.perspectiveTransform(o.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((q - p) ** 2, axis=1))))


@dataclass
class BoardView:
    corners: np.ndarray       # (N, 1, 2) a resolución completa
    center: tuple             # centro normalizado (0..1, 0..1)
    scale: float              # diagonal del tablero / diagonal de la imagen
    yaw: float                # giro aproximado (grados)
    pitch: float
    cell: int                 # zona 0..8 (3 × 3)
    tilt: str                 # frente, izquierda, derecha, arriba o abajo
    jpg: bytes | None = None  # imagen de la vista (para revisarla después)


class CalibrationSession:
    def __init__(self, calibration: Calibration | None = None):
        self.cal = calibration or Calibration()
        self.views: list[BoardView] = []
        self.size = None
        self._prev = None                 # esquinas del cuadro anterior (para "quieto")
        self._prev_id = None
        self._still = False
        self.auto_capture = True
        lo, hi = self.cal.hsv or config.HSV_RANGES[config.BALL_COLOR]
        self.tracker = ColorTracker(TrackerParams(hsv_low=tuple(lo), hsv_high=tuple(hi)))
        self.color_stats = None
        self.last_detection = None

    # ==================================================================
    # 1. Lente
    # ==================================================================
    def _find_board(self, frame):
        """Detección rápida en una copia reducida y refinamiento a resolución completa.

        Devuelve (esquinas, tamaño del cuadro en px, ancho de borde en px) o None.
        La ventana de cornerSubPix se adapta al tamaño de los cuadros: una ventana
        mayor que el cuadro hace saltar las esquinas a la vecina.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = min(1.0, 960 / gray.shape[1])
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
        ok, c = cv2.findChessboardCorners(small, config.CHESS_INNER,
                                          cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                                          | cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            return None
        c = (c / f).astype(np.float32)
        nx, ny = config.CHESS_INNER
        grid = c.reshape(ny, nx, 2)
        sq = float(min(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2)),
                       np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2))))
        win = int(np.clip(round(0.3 * sq), 3, 11))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
        c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1), crit)
        try:
            edge = float(cv2.estimateChessboardSharpness(gray, config.CHESS_INNER, c)[0][0])
        except cv2.error:
            edge = 0.0
        return c, sq, edge

    def describe(self, corners, size):
        """Posición, tamaño e inclinación aproximados del tablero en una vista."""
        W, H = size
        pts = corners.reshape(-1, 2)
        cx, cy = pts.mean(axis=0) / [W, H]
        span = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        scale = span / np.hypot(W, H)
        # inclinación con una cámara supuesta (f = ancho): basta para clasificar
        K = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]], float)
        obj = chessboard_object_points()
        ok, rv, _ = cv2.solvePnP(obj, pts.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        R = cv2.Rodrigues(rv)[0]
        n = R[:, 2]                                   # normal del tablero en la cámara
        if n[2] > 0:
            n = -n
        yaw = float(np.degrees(np.arctan2(n[0], -n[2])))
        pitch = float(np.degrees(np.arctan2(n[1], -n[2])))
        col = min(int(cx * 3), 2)
        row = min(int(cy * 3), 2)
        if max(abs(yaw), abs(pitch)) < INCLINACION_GRADOS:
            tilt = "frente"
        elif abs(yaw) >= abs(pitch):
            tilt = "izquierda" if yaw < 0 else "derecha"
        else:
            tilt = "arriba" if pitch < 0 else "abajo"
        return BoardView(corners, (float(cx), float(cy)), float(scale), yaw, pitch,
                         row * 3 + col, tilt)

    def _is_new(self, v: BoardView):
        for o in self.views:
            same_place = np.hypot(v.center[0] - o.center[0], v.center[1] - o.center[1]) < 0.10
            same_size = abs(v.scale - o.scale) < 0.06
            same_tilt = abs(v.yaw - o.yaw) < 8 and abs(v.pitch - o.pitch) < 8
            if same_place and same_size and same_tilt:
                return False
        return True

    def lens_step(self, frame, capture=False, frame_id=None):
        """Procesa un cuadro del paso 1. Devuelve (imagen anotada, mensaje).

        Con auto_capture, guarda la vista sola cuando el tablero está quieto (entre dos
        cuadros distintos de la cámara), nítido, de tamaño suficiente y distinto de los
        anteriores; capture=True omite solo la condición de «quieto».
        frame_id identifica el cuadro: con cámaras lentas la ventana ve el mismo cuadro
        varias veces y no debe tomarlo como «quieto».
        """
        h, w = frame.shape[:2]
        self.size = (w, h)
        vis = frame.copy()
        self._draw_coverage(vis)
        found = self._find_board(frame)
        msg = "Muestra el tablero completo a la cámara"
        if found is not None:
            corners, sq, edge = found
            v = self.describe(corners, self.size)
            repeated = frame_id is not None and frame_id == self._prev_id
            if not repeated:
                still = (self._prev is not None and self._prev.shape == corners.shape and
                         np.abs(corners - self._prev).max() < 0.002 * w)
                self._prev = corners
                self._prev_id = frame_id
                self._still = still
            still = getattr(self, "_still", False)
            sharp_limit = max(4.0 * w / 1280, 0.15 * sq)
            blurry = edge > sharp_limit
            small = sq < 12 or v.scale < 0.2
            bent = board_flatness_px(corners) > max(1.0, 0.03 * sq)
            new = self._is_new(v)
            ok_quality = not blurry and not small and not bent
            color = VERDE if (new and ok_quality) else (ROJO if not ok_quality else AMARILLO)
            cv2.drawChessboardCorners(vis, config.CHESS_INNER, corners, True)
            pts = corners.reshape(-1, 2)
            x0, y0 = pts.min(axis=0).astype(int)
            x1, y1 = pts.max(axis=0).astype(int)
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, max(2, w // 400))
            if small:
                msg = "Tablero muy pequeño en la imagen: acércalo a la cámara"
            elif bent:
                msg = "El tablero está doblado: pégalo en cartón rígido o en una tabla"
            elif blurry:
                msg = "Imagen borrosa: mantén el tablero quieto o agrega luz"
            elif not new:
                msg = "Esa vista ya la tienes: muévelo a otra zona o inclínalo más"
            elif capture or (self.auto_capture and still and not repeated):
                ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                v.jpg = buf.tobytes() if ok_jpg else None
                self.views.append(v)
                msg = f"Vista {len(self.views)} guardada ({v.tilt}). Cambia de lugar o de inclinación."
            elif not still:
                msg = "Tablero detectado: mantenlo quieto un momento"
            else:
                msg = "Tablero detectado"
        else:
            self._prev = None
            self._still = False
        self._put(vis, f"Vistas: {len(self.views)}/{MIN_VISTAS}  |  {msg}")
        return vis, msg

    def coverage(self):
        cells = {v.cell for v in self.views}
        tilts = {v.tilt for v in self.views}
        return cells, tilts

    def lens_ready(self):
        cells, tilts = self.coverage()
        return (len(self.views) >= MIN_VISTAS and CELDAS_OBLIGATORIAS <= cells and
                len(tilts) >= MIN_INCLINACIONES)

    def loaded_lens_problems(self, frame_size):
        """Problemas de una lente cargada de calibration.json (no calculada en esta sesión)."""
        from .calibration import check_intrinsics
        c = self.cal
        if c.K is None or c.intrinsic_report is not None:
            return []
        probs = check_intrinsics(c.K, c.dist, frame_size)
        if c.size and tuple(c.size) != tuple(frame_size):
            probs.insert(0, f"se calibró a {c.size[0]} × {c.size[1]} y la cámara entrega "
                            f"{frame_size[0]} × {frame_size[1]}")
        return probs

    def lens_missing(self):
        """Lista de lo que falta para poder calcular la calibración de la lente."""
        cells, tilts = self.coverage()
        out = []
        if len(self.views) < MIN_VISTAS:
            out.append(f"faltan {MIN_VISTAS - len(self.views)} vistas")
        names = ["esquina arriba-izq.", "arriba", "esquina arriba-der.", "izquierda", "centro",
                 "derecha", "esquina abajo-izq.", "abajo", "esquina abajo-der."]
        libres = [names[i] for i in sorted(CELDAS_OBLIGATORIAS - cells)]
        if libres:
            out.append("lleva el tablero a: " + ", ".join(libres))
        if len(tilts) < MIN_INCLINACIONES:
            faltan = [t for t in ("frente", "izquierda", "derecha", "arriba", "abajo") if t not in tilts]
            out.append("inclínalo hacia: " + ", ".join(faltan))
        return out

    def compute_lens(self):
        """Calibra y descarta las vistas con error muy alto (tablero doblado o movido)."""
        views = list(self.views)
        self.removed_views = 0
        rep = self.cal.calibrate_from_corners([v.corners for v in views], self.size)
        for _ in range(3):
            err = np.array(rep.per_view_px)
            limit = max(1.0, 3 * float(np.median(err)))
            bad = err > limit
            if not bad.any() or len(views) - bad.sum() < 10:
                break
            views = [v for v, b in zip(views, bad) if not b]
            self.removed_views += int(bad.sum())
            rep = self.cal.calibrate_from_corners([v.corners for v in views], self.size)
        self.views = views
        return rep

    def fix_focal(self, frame, distance_m, folder=None):
        """Fija f con la distancia cámara–pared (vistas de esta sesión o de vistas_lente)."""
        views = [v.corners for v in self.views]
        size = self.size or (frame.shape[1], frame.shape[0])
        if not views and folder is not None:
            from pathlib import Path
            npz = Path(folder) / "vistas_lente" / "esquinas.npz"
            if npz.exists():
                d = np.load(npz)
                views = list(d["corners"])
                size = tuple(int(x) for x in d["size"])
        if tuple(size) != (frame.shape[1], frame.shape[0]):
            raise RuntimeError("Las vistas del tablero son de otra resolución")
        if not views:
            raise RuntimeError("No hay vistas del tablero: calibra la lente (pestaña 2) primero")
        return self.cal.fix_focal_with_distance(views, size, frame, distance_m)

    def save_views(self, folder):
        """Guarda las imágenes de las vistas usadas y su error, para revisarlas."""
        from pathlib import Path
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("vista_*.jpg"):
            old.unlink()
        rep = self.cal.intrinsic_report
        errs = list(rep.per_view_px) if rep is not None else []
        rows = ["vista,zona,inclinacion,giro_grados,cabeceo_grados,tamano,error_px"]
        for k, v in enumerate(self.views, 1):
            if v.jpg:
                (folder / f"vista_{k:02d}.jpg").write_bytes(v.jpg)
            e = f"{errs[k - 1]:.3f}" if k - 1 < len(errs) else ""
            rows.append(f"{k},{v.cell},{v.tilt},{v.yaw:.1f},{v.pitch:.1f},{v.scale:.3f},{e}")
        (folder / "vistas.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        np.savez(folder / "esquinas.npz", size=np.array(self.size),
                 corners=np.array([v.corners.reshape(-1, 2) for v in self.views]))
        return folder

    def remove_last_view(self):
        if self.views:
            self.views.pop()

    def _draw_coverage(self, vis):
        """Cuadrícula 3 × 3: las zonas con vista quedan sombreadas en verde."""
        h, w = vis.shape[:2]
        cells, _ = self.coverage()
        overlay = vis.copy()
        for i in range(9):
            r, c = divmod(i, 3)
            p0 = (c * w // 3, r * h // 3)
            p1 = ((c + 1) * w // 3, (r + 1) * h // 3)
            if i in cells:
                cv2.rectangle(overlay, p0, p1, VERDE, -1)
            cv2.rectangle(vis, p0, p1, BLANCO, 1)
        cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)

    # ==================================================================
    # 2. Plano
    # ==================================================================
    def set_plane(self, width_m, height_m):
        if not (0.1 <= width_m <= 5 and 0.1 <= height_m <= 5):
            raise ValueError("Las distancias deben estar entre 0.10 y 5 m")
        self.cal.plane_w = float(width_m)
        self.cal.plane_h = float(height_m)

    def plane_step(self, frame):
        """Marca los marcadores detectados. Devuelve (imagen, ids encontrados)."""
        found = self.cal.detect_markers(frame)
        vis = frame.copy()
        th = max(2, frame.shape[1] // 400)
        for mid in config.MARKER_IDS:
            if mid in found:
                c = found[mid].astype(np.int32)
                cv2.polylines(vis, [c.reshape(-1, 1, 2)], True, VERDE, th)
                cv2.putText(vis, f"M{mid + 1}", tuple(c[0]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8 * th / 2, VERDE, th)
        faltan = [f"M{m + 1}" for m in config.MARKER_IDS if m not in found]
        txt = "Los 4 marcadores detectados" if not faltan else "Faltan: " + ", ".join(faltan)
        self._put(vis, txt)
        if self.cal.H is not None and self.cal.rvec is not None and self.cal.K is not None:
            self._draw_plane_outline(vis)
        return vis, sorted(found)

    def calibrate_plane(self, frame):
        if self.cal.K is None:
            raise RuntimeError("Primero calibra la lente (paso 1)")
        return self.cal.calibrate_plane(frame)

    def _draw_plane_outline(self, vis):
        w, h = self.cal.plane_w, self.cal.plane_h
        n = 40
        edge = np.concatenate([np.column_stack([np.linspace(0, w, n), np.zeros(n)]),
                               np.column_stack([np.full(n, w), np.linspace(0, h, n)]),
                               np.column_stack([np.linspace(w, 0, n), np.full(n, h)]),
                               np.column_stack([np.zeros(n), np.linspace(h, 0, n)])])
        pts = self.cal.world_to_px(np.column_stack([edge, np.zeros(len(edge))]))
        cv2.polylines(vis, [pts.astype(np.int32).reshape(-1, 1, 2)], True, AMARILLO,
                      max(2, vis.shape[1] // 500))

    # ==================================================================
    # 3. Color del objeto
    # ==================================================================
    def pick_color(self, frame, x, y, radius=None, rect=None):
        """Rango HSV a partir de un clic (círculo alrededor de x, y) o de un rectángulo.

        El tono se trata como ángulo (los rojos cruzan 0/180). Los límites dejan
        margen para el sombreado de la esfera y los cambios de luz.
        """
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros((h, w), np.uint8)
        if rect is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in rect]
            x0, x1 = sorted((max(0, x0), min(w - 1, x1)))
            y0, y1 = sorted((max(0, y0), min(h - 1, y1)))
            mask[y0:y1 + 1, x0:x1 + 1] = 255
        else:
            r = int(radius or max(4, w // 160))
            cv2.circle(mask, (int(x), int(y)), r, 255, -1)
        px = hsv[mask > 0].astype(float)
        if len(px) < 5:
            raise ValueError("Selecciona una zona más grande del objeto")
        s_med, v_med = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
        if v_med < 90 and s_med < 90:
            # Objeto negro o muy oscuro: su tono no es confiable (es casi gris), pero
            # destaca por lo oscuro sobre una pared clara. Se segmenta por brillo (V).
            v_hi = int(np.clip(np.percentile(px[:, 2], 95) + 25, 60, 110))
            low, high = (0, 0, 0), (179, 255, v_hi)
            self.set_hsv(low, high)
            self.color_stats = dict(h=float(np.median(px[:, 0])), s=s_med, v=v_med,
                                    n=int(len(px)), oscuro=True)
            return low, high
        ang = px[:, 0] * (2 * np.pi / 180)
        mean_ang = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
        hue_c = (np.degrees(mean_ang) / 2) % 180
        dev = ((px[:, 0] - hue_c + 90) % 180) - 90               # desviación con signo
        spread = max(abs(np.percentile(dev, 5)), abs(np.percentile(dev, 95)))
        dh = int(np.clip(round(spread + 6), 6, 25))
        # S y V con margen amplio: el borde de una esfera es más oscuro que el centro
        s_lo = int(np.clip(min(np.percentile(px[:, 1], 5) - 40, 0.5 * np.median(px[:, 1])), 40, 200))
        v_lo = int(np.clip(min(np.percentile(px[:, 2], 5) - 50, 0.45 * np.median(px[:, 2])), 30, 200))
        low = (int(round(hue_c - dh)) % 180, s_lo, v_lo)
        high = (int(round(hue_c + dh)) % 180, 255, 255)
        self.set_hsv(low, high)
        self.color_stats = dict(h=float(hue_c), s=float(np.median(px[:, 1])),
                                v=float(np.median(px[:, 2])), n=int(len(px)))
        if self.color_stats["s"] < 70:
            self.color_stats["aviso"] = ("el objeto tiene poca saturación (color pálido o gris): "
                                         "puede confundirse con el fondo; usa un objeto de color intenso")
        return low, high

    def set_hsv(self, low, high):
        low = tuple(int(v) for v in low)
        high = tuple(int(v) for v in high)
        self.tracker.set_hsv(low, high)
        self.cal.hsv = (low, high)

    def color_step(self, frame, show_mask=False):
        """Vista previa del color: máscara y detección. Devuelve (imagen, información)."""
        det = self.tracker.detect(frame)
        mask = self.tracker.segment(frame)
        h, w = frame.shape[:2]
        if show_mask:
            vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        else:
            vis = frame.copy()
            tint = vis.copy()
            tint[mask > 0] = (255, 0, 255)
            cv2.addWeighted(tint, 0.35, vis, 0.65, 0, vis)
        info = dict(detectado=det is not None, fondo_pct=0.0)
        total = float((mask > 0).sum())
        if det is not None:
            cv2.circle(vis, (int(det.u), int(det.v)), int(det.radius_px), VERDE, max(2, w // 400))
            ball = np.zeros_like(mask)
            cv2.circle(ball, (int(det.u), int(det.v)), int(det.radius_px * 1.3), 255, -1)
            outside = float(((mask > 0) & (ball == 0)).sum())
            info.update(area_px=det.area_px, circularidad=det.circularity,
                        diametro_px=2 * det.radius_px,
                        fondo_pct=100 * outside / max(total, 1))
            txt = (f"Objeto detectado: {2 * det.radius_px:.0f} px, circularidad {det.circularity:.2f}"
                   + ("  |  OJO: el fondo también coincide" if info["fondo_pct"] > 30 else ""))
        else:
            txt = ("No se detecta el objeto: haz clic sobre él o ajusta los rangos"
                   if total < 50 else "Hay zonas del color, pero ninguna con forma de pelota")
        self.last_detection = det
        lo, hi = self.tracker.p.hsv_low, self.tracker.p.hsv_high
        self._put(vis, txt)
        self._put(vis, f"HSV bajo {tuple(lo)}  alto {tuple(hi)}", row=2)
        return vis, info

    # ==================================================================
    # 4. Tamaño aparente (opcional, modo 3D)
    # ==================================================================
    def size_sample(self, frame, point=None):
        """Diámetro medido con la pelota apoyada en un punto conocido (por defecto, el
        centro del plano). Devuelve (punto, diámetro) o None si no se detecta."""
        if self.cal.H is None:
            raise RuntimeError("Primero calibra el plano (paso 2)")
        det = self.tracker.detect(frame)
        if det is None:
            return None
        P = np.array(point if point is not None else
                     (self.cal.plane_w / 2, self.cal.plane_h / 2, self.cal.ball_diameter / 2))
        return P, ideal_diameter(self.cal, det)

    def calibrate_size(self, samples):
        if len(samples) < 5:
            raise RuntimeError("Se necesitan al menos 5 cuadros con la pelota detectada")
        return self.cal.calibrate_diameter(samples)

    # ==================================================================
    # 5. Guardar
    # ==================================================================
    def summary(self):
        c = self.cal
        lines = []
        if c.intrinsic_report:
            r = c.intrinsic_report
            lines.append(f"Lente: RMS {r.rms_px:.3f} px, f = {r.K[0, 0]:.0f} px "
                         f"({'aceptada' if r.accepted else 'NO aceptada'})")
        elif c.K is not None:
            lines.append(f"Lente: cargada (f = {c.K[0, 0]:.0f} px)")
        else:
            lines.append("Lente: sin calibrar")
        if c.plane_report:
            p = c.plane_report
            lines.append(f"Plano {c.plane_w:.3f} × {c.plane_h:.3f} m: error {p.rms_mm:.2f} mm RMS, "
                         f"{p.max_mm:.2f} mm máx. ({'aceptado' if p.accepted else 'NO aceptado'})")
        elif c.H is not None:
            lines.append(f"Plano {c.plane_w:.3f} × {c.plane_h:.3f} m: cargado")
        else:
            lines.append("Plano: sin calibrar")
        lines.append(f"Color: HSV {c.hsv[0]} a {c.hsv[1]}" if c.hsv else "Color: el de config.py")
        if c.diam_offset_px:
            lines.append(f"Tamaño aparente: corrección {c.diam_offset_px:+.2f} px")
        if c.size:
            lines.append(f"Resolución: {c.size[0]} × {c.size[1]}")
        return lines

    def can_save(self):
        c = self.cal
        ok_lens = c.K is not None and (c.intrinsic_report is None or c.intrinsic_report.accepted)
        ok_plane = c.H is not None and (c.plane_report is None or c.plane_report.accepted)
        return ok_lens and ok_plane

    def save(self, path):
        self.cal.save(path)

    # ------------------------------------------------------------------
    @staticmethod
    def _put(img, text, row=1):
        w = img.shape[1]
        s = max(0.6, w / 1600)
        th = max(1, int(round(2 * s)))
        y = int(36 * s * row) + 6
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, s, BLANCO, th, cv2.LINE_AA)
