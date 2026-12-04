"""Calibración de la cámara y del plano de pruebas (Entregable 3, sección 3.2).

Parte A (una vez por cámara): K y distorsión con un tablero de ajedrez
(Zhang, 2000). Parte B (cada sesión): pose del plano y homografía a partir
de los cuatro marcadores ArUco de las esquinas.

Conversión de píxeles a metros, tres modos:
    "homografia"   plano z = 0 con la homografía H (modo del Entregable 3)
    "plano"        rayo de la cámara intersecado con el plano z = z_pelota
                   (ajuste del Entregable 4: corrige el paralaje)
    "3d"           profundidad por tamaño aparente (Ecuaciones 2 y 3, experimental)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import cv2

from . import config
from .virtual_camera import chessboard_object_points


@dataclass
class IntrinsicReport:
    n_images: int
    n_used: int
    rms_px: float
    K: np.ndarray
    dist: np.ndarray
    per_view_px: list = field(default_factory=list)
    accepted: bool = False
    problems: list = field(default_factory=list)


@dataclass
class PlaneReport:
    ids_found: list
    rms_mm: float
    max_mm: float
    scale_mm_per_px: float
    accepted: bool
    marker_rot_deg: dict = None   # giro de cada marcador respecto a la línea M1→M2 (no afecta)


def check_intrinsics(K, dist, size):
    """Revisa que K tenga valores físicamente posibles para una cámara web.

    Un RMS bajo no basta: si todas las vistas del tablero tienen la misma
    inclinación (por ejemplo, el tablero pegado en la pared y la cámara fija),
    la distancia focal no se puede determinar y sale un valor absurdo.
    """
    W, H = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    out = []
    if not (0.4 * W <= fx <= 3.0 * W):
        out.append(f"f_x = {fx:.0f} px fuera de lo esperado para {W} px de ancho "
                   f"({0.4 * W:.0f} a {3.0 * W:.0f} px)")
    if abs(fx - fy) > 0.05 * fx:
        out.append(f"f_x y f_y difieren {abs(fx - fy) / fx * 100:.0f} % (deben ser casi iguales)")
    if abs(cx - W / 2) > 0.2 * W or abs(cy - H / 2) > 0.2 * H:
        out.append(f"centro óptico ({cx:.0f}, {cy:.0f}) lejos del centro de la imagen ({W / 2:.0f}, {H / 2:.0f})")
    if np.abs(np.asarray(dist).ravel()[:2]).max() > 2.0:
        out.append(f"coeficientes de distorsión demasiado grandes (k1 = {dist[0]:.2f}, k2 = {dist[1]:.2f})")
    return out


class Calibration:
    def __init__(self, K=None, dist=None):
        self.K = None if K is None else np.asarray(K, float)
        self.dist = None if dist is None else np.asarray(dist, float)
        self.rvec = None
        self.tvec = None
        self.H = None                       # píxel ideal -> (X, Y) en m sobre z = 0
        self.scale_mm_per_px = None
        self.diam_offset_px = 0.0           # corrección del diámetro aparente (modo 3d)
        self.size = None                    # (ancho, alto) de las imágenes calibradas
        self.plane_w = config.PLANE_W       # distancias medidas entre centros de marcadores (m)
        self.plane_h = config.PLANE_H
        self.hsv = None                     # (bajo, alto) del objeto, tomado en el asistente
        self.camera_index = None
        self.camera_resolution = None
        self.camera_backend = None            # "dshow" / "msmf" en Windows
        self.ball_diameter = config.BALL_DIAMETER   # m (diámetro real de la pelota usada)
        self.intrinsic_report = None
        self.plane_report = None
        self._maps = None

    # ------------------------------------------------------------------
    # Parte A: intrínseca
    # ------------------------------------------------------------------
    @staticmethod
    def find_board(gray, inner=config.CHESS_INNER):
        """Esquinas del tablero refinadas a subpíxel, o None."""
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, inner, flags)
        if not ok:
            return None
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)

    def calibrate_camera(self, images, inner=config.CHESS_INNER, square=config.CHESS_SQUARE,
                         fix_k3=True):
        """fix_k3=True fija k3 = 0 (ajuste del Entregable 4, ver sección 3)."""
        img_pts, size = [], None
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            size = gray.shape[::-1]
            corners = self.find_board(gray, inner)
            if corners is not None:
                img_pts.append(corners)
        return self.calibrate_from_corners(img_pts, size, inner, square, fix_k3,
                                           n_images=len(images))

    def calibrate_from_corners(self, img_pts, size, inner=config.CHESS_INNER,
                               square=config.CHESS_SQUARE, fix_k3=True, n_images=None):
        """Calibración intrínseca con esquinas ya detectadas (las usa el asistente)."""
        if len(img_pts) < 3:
            raise RuntimeError("Se necesitan al menos 3 vistas válidas del tablero")
        obj = chessboard_object_points(inner, square)
        obj_pts = [obj] * len(img_pts)
        img_pts = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in img_pts]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, tuple(size), None,
                                                         None, flags=cv2.CALIB_FIX_K3 if fix_k3 else 0)
        self.lens_model = "k3 = 0" if fix_k3 else "k3 libre"
        if fix_k3:
            # lentes gran angular (cámaras de laptop) necesitan el término k3: se usa si
            # baja claramente el error y el resultado es físicamente válido
            r2, K2, d2, rv2, tv2 = cv2.calibrateCamera(obj_pts, img_pts, tuple(size), None, None)
            if r2 < 0.85 * rms and not check_intrinsics(K2, d2.ravel(), size):
                rms, K, dist, rvecs, tvecs = r2, K2, d2, rv2, tv2
                self.lens_model = "k3 libre (gran angular)"
        if check_intrinsics(K, dist.ravel(), size):
            # Vistas con poca variedad de inclinación: la focal y el centro óptico se
            # "compensan" entre sí y salen absurdos. Se repite con el centro óptico fijo
            # en el centro de la imagen (correcto en casi todas las cámaras web).
            W, H = size
            K0 = np.array([[1.2 * W, 0, (W - 1) / 2], [0, 1.2 * W, (H - 1) / 2], [0, 0, 1]])
            fl = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
            r3, K3, d3, rv3, tv3 = cv2.calibrateCamera(obj_pts, img_pts, tuple(size), K0, None,
                                                       flags=fl | cv2.CALIB_FIX_K3)
            if not check_intrinsics(K3, d3.ravel(), size):
                rms, K, dist, rvecs, tvecs = r3, K3, d3, rv3, tv3
                self.lens_model = "k3 = 0, centro óptico fijo"
        per_view = []
        for o, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
            proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
            diff = proj.reshape(-1, 2) - np.asarray(ip).reshape(-1, 2)
            per_view.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
        self.K, self.dist = K, dist.ravel()
        self._maps = None
        self.size = tuple(int(x) for x in size)
        problems = check_intrinsics(K, self.dist, size)
        if rms >= config.MAX_RMS_INTRINSIC_PX:
            problems.insert(0, f"RMS de {rms:.2f} px (criterio: menos de {config.MAX_RMS_INTRINSIC_PX} px)")
        self.intrinsic_report = IntrinsicReport(n_images or len(img_pts), len(img_pts), float(rms),
                                                K, self.dist, per_view, not problems, problems)
        self._img_pts = img_pts
        return self.intrinsic_report

    # ------------------------------------------------------------------
    # Corrección de lente
    # ------------------------------------------------------------------
    def undistort_points(self, pts):
        """Píxeles reales -> píxeles ideales (sin distorsión, misma K)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, self.K, self.dist, P=self.K).reshape(-1, 2)

    def undistort(self, frame):
        """Cuadro completo sin distorsión (para mostrarlo en la GUI)."""
        h, w = frame.shape[:2]
        if self._maps is None or self._maps[2] != (w, h):
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (w, h),
                                                 cv2.CV_16SC2)
            self._maps = (m1, m2, (w, h))
        return cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    # Parte B: plano de pruebas
    # ------------------------------------------------------------------
    def marker_world_corners(self):
        """Las 4 esquinas (TL, TR, BR, BL) de cada marcador, en m, sobre z = 0."""
        s = config.MARKER_SIZE / 2
        out = {}
        for mid, (X, Y, _) in zip(config.MARKER_IDS,
                                  config.world_plane_corners(self.plane_w, self.plane_h)):
            out[mid] = np.array([[X - s, Y + s, 0], [X + s, Y + s, 0],
                                 [X + s, Y - s, 0], [X - s, Y - s, 0]], float)
        return out

    def detect_markers(self, frame):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, params)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        found = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in config.MARKER_IDS:
                    found[int(i)] = c.reshape(4, 2)
        return found

    def check_frame_size(self, frame):
        """La calibración solo vale para la resolución con que se hizo."""
        h, w = frame.shape[:2]
        if self.size and (w, h) != tuple(self.size):
            raise RuntimeError(
                f"La cámara entrega {w} × {h}, pero la calibración se hizo a "
                f"{self.size[0]} × {self.size[1]}. Usa --resolucion {self.size[0]}x{self.size[1]} "
                f"o vuelve a calibrar a {w} × {h}.")

    def calibrate_plane(self, frame):
        if self.K is None:
            raise RuntimeError("Primero calibra la cámara (parte A)")
        self.check_frame_size(frame)
        h, w = frame.shape[:2]
        problems = check_intrinsics(self.K, self.dist, (w, h))
        if problems:
            raise RuntimeError(
                "La calibración de la lente que está guardada no es válida para esta cámara "
                f"a {w} × {h} (" + "; ".join(problems) + "). Repite la calibración de la lente "
                "(asistente, pestaña 2 · Lente) con esta misma resolución y después calibra el plano.")
        found = self.detect_markers(frame)
        if len(found) < 4:
            raise RuntimeError(f"Se detectaron {len(found)} de 4 marcadores: {sorted(found)}")
        world = self.marker_world_corners()
        img = np.vstack([found[i] for i in config.MARKER_IDS])
        ideal = self.undistort_points(img)
        # Lo que se mide con la cinta son los CENTROS; un marcador pegado un poco
        # chueco (1-3°) no cambia nada de la medición. Por eso se estima el giro de
        # cada marcador y se descuenta antes del ajuste final con las 16 esquinas.
        rot = {i: 0.0 for i in config.MARKER_IDS}
        for _ in range(2):
            obj = np.vstack([world[i] for i in config.MARKER_IDS])
            self.H, _ = cv2.findHomography(ideal, obj[:, :2], 0)
            mapped = self._apply_h(ideal).reshape(len(config.MARKER_IDS), 4, 2)
            for k, i in enumerate(config.MARKER_IDS):
                c_w = world[i][:, :2] - world[i][:, :2].mean(axis=0)
                c_m = mapped[k] - mapped[k].mean(axis=0)
                a = np.arctan2(np.sum(c_w[:, 0] * c_m[:, 1] - c_w[:, 1] * c_m[:, 0]),
                               np.sum(c_w * c_m))
                rot[i] += float(np.degrees(a))
                cs, sn = np.cos(a), np.sin(a)
                ctr = world[i].mean(axis=0)
                d = world[i] - ctr
                world[i] = ctr + np.column_stack([cs * d[:, 0] - sn * d[:, 1],
                                                  sn * d[:, 0] + cs * d[:, 1], d[:, 2]])
        obj = np.vstack([world[i] for i in config.MARKER_IDS])
        self.H, _ = cv2.findHomography(ideal, obj[:, :2], 0)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
        self.rvec, self.tvec = rvec.ravel(), tvec.ravel()
        mapped = self._apply_h(ideal)
        err = np.linalg.norm(mapped - obj[:, :2], axis=1) * 1000
        # escala en el centro del plano: metros que abarca un píxel
        c = np.array([[self.plane_w / 2, self.plane_h / 2]])
        Hinv = np.linalg.inv(self.H)
        p = self._apply(Hinv, c)
        q = self._apply(self.H, p + [1.0, 0.0])
        self.scale_mm_per_px = float(np.linalg.norm(q - c) * 1000)
        self.plane_report = PlaneReport(sorted(found), float(np.sqrt(np.mean(err ** 2))),
                                        float(err.max()), self.scale_mm_per_px,
                                        float(err.max()) < config.MAX_PLANE_ERROR_M * 1000,
                                        rot)
        return self.plane_report

    def measure_markers(self, frame):
        """Mide con la cámara dónde están los marcadores (sin usar ancho ni alto).

        Sirve para comprobar las distancias medidas con cinta. Usa que los cuatro
        marcadores están en un mismo plano y que cada uno mide MARKER_SIZE de lado:
        el plano se ajusta a los centros, las esquinas se proyectan sobre él y la
        escala sale del tamaño de los marcadores (≈ 1 % de exactitud).
        Devuelve un dict con distancias (m), avisos y la inclinación del plano.
        """
        if self.K is None:
            raise RuntimeError("Primero calibra la lente")
        found = self.detect_markers(frame)
        if len(found) < 4:
            raise RuntimeError(f"Se detectaron {len(found)} de 4 marcadores")
        s = config.MARKER_SIZE
        sq = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0],
                       [-s / 2, -s / 2, 0]], float)
        ids = list(config.MARKER_IDS)
        img = np.vstack([found[i] for i in ids]).astype(np.float64)
        rays = cv2.undistortPoints(img.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        rays = np.column_stack([rays, np.ones(len(rays))])
        C = []
        for i in ids:
            ok, rv, tv = cv2.solvePnP(sq, found[i].astype(np.float64), self.K, self.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
            C.append(tv.ravel())
        C = np.array(C)
        for _ in range(5):
            c0 = C.mean(axis=0)
            n = np.linalg.svd(C - c0)[2][-1]
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            X = rays * (d / (rays @ n))[:, None]
            corners = X.reshape(4, 4, 3)
            sides = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
            k = s / float(np.mean(sides))
            X *= k
            corners = X.reshape(4, 4, 3)
            C = corners.mean(axis=1)
        sides = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
        m1, m2, m3, m4 = C
        ex = (m2 - m1) / np.linalg.norm(m2 - m1)
        ey = np.cross(n, ex)
        if ey @ (m4 - m1) < 0:
            ey = -ey
        avisos = []
        p2 = np.array([[(m - m1) @ ex, (m - m1) @ ey] for m in C])     # en el plano
        def _turn(a, b):
            return a[0] * b[1] - a[1] * b[0]
        turns = [_turn(p2[(k + 1) % 4] - p2[k], p2[(k + 2) % 4] - p2[(k + 1) % 4])
                 for k in range(4)]
        if not all(t > 0 for t in turns):
            avisos.append("los marcadores no están en su lugar (hay dos intercambiados): "
                          "M1 abajo-izq., M2 abajo-der., M3 arriba-der., M4 arriba-izq.")
        # orientación: en cada marcador, la esquina TL→TR debe apuntar de M1 hacia M2
        angs = []
        for j, i in enumerate(ids):
            top = corners[j, 1] - corners[j, 0]
            angs.append(float(np.degrees(np.arctan2(top @ ey, top @ ex))))
        if all(abs(a) > 150 for a in angs):
            avisos.append("los cuatro marcadores están de cabeza: o la hoja está al revés o "
                          "M1 y M2 están intercambiados")
        else:
            for a, i in zip(angs, ids):
                if abs(a) > 10:
                    avisos.append(f"M{i + 1} está girado unos {abs(a):.0f}° (su borde superior "
                                  f"debe quedar hacia arriba, paralelo a la línea M1→M2)")
        if np.std(sides) / s > 0.03:
            avisos.append("los marcadores no se ven del mismo tamaño: revisa que estén impresos "
                          "al 100 % y bien planos")
        dist = lambda a, b: float(np.linalg.norm(a - b))
        out = {
            "ancho_abajo": dist(m1, m2), "ancho_arriba": dist(m4, m3),
            "alto_izq": dist(m1, m4), "alto_der": dist(m2, m3),
            "diag_13": dist(m1, m3), "diag_24": dist(m2, m4),
            "distancia_camara": float(np.linalg.norm(C.mean(axis=0))),
            "distancia_pared": float(abs(n @ C.mean(axis=0))),   # perpendicular al plano
            "inclinacion_grados": float(np.degrees(np.arccos(min(1.0, abs(n[2]))))),
            "avisos": avisos,
        }
        out["pos"] = p2                       # centros en el plano: M1 = (0, 0), M2 sobre x
        if frame is not None:
            H_img, W_img = frame.shape[:2]
            m = 0.03 * max(W_img, H_img)
            out["en_el_borde"] = [i for i in ids
                                  if (found[i][:, 0].min() < m or found[i][:, 1].min() < m or
                                      found[i][:, 0].max() > W_img - m or
                                      found[i][:, 1].max() > H_img - m)]
        else:
            out["en_el_borde"] = []
        out["ancho"] = (out["ancho_abajo"] + out["ancho_arriba"]) / 2
        out["alto"] = (out["alto_izq"] + out["alto_der"]) / 2
        return out

    def fix_focal_with_distance(self, views, size, frame, distance_m, iters=4):
        """Fija la distancia focal con la distancia cámara–pared medida con cinta.

        Con un lente de campo estrecho y el tablero chico en la imagen, las vistas
        del tablero casi no determinan f (el error cambia muy poco entre f = 1600 y
        2400 px). En cambio, la distancia a la pared sí: los marcadores se ven del
        tamaño que corresponde a esa distancia. Se ajusta f hasta que la distancia
        medida por la cámara coincida con la de la cinta, recalculando la
        distorsión con las vistas del tablero (centro óptico fijo, f fija).
        """
        if not views:
            raise RuntimeError("No hay vistas del tablero guardadas")
        W, H = size
        obj = chessboard_object_points(config.CHESS_INNER, config.CHESS_SQUARE)
        img_pts = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in views]
        f = float(self.K[0, 0]) if self.K is not None else 1.2 * W
        fl = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_FOCAL_LENGTH |
              cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
              cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
        for _ in range(iters):
            K0 = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
            rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(img_pts), img_pts, tuple(size),
                                                        K0, np.zeros(5), flags=fl)
            self.K, self.dist, self._maps = K, dist.ravel(), None
            m = self.measure_markers(frame)
            f *= distance_m / m["distancia_pared"]      # la distancia escala con f
        K0 = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(img_pts), img_pts, tuple(size),
                                                    K0, np.zeros(5), flags=fl)
        self.K, self.dist, self._maps = K, dist.ravel(), None
        self.size = (int(W), int(H))
        per_view = []
        for ip, r_, t_ in zip(img_pts, rv, tv):
            proj, _ = cv2.projectPoints(obj, r_, t_, K, dist)
            per_view.append(float(np.sqrt(np.mean(np.sum((proj - ip).reshape(-1, 2) ** 2, axis=1)))))
        problems = check_intrinsics(K, self.dist, size)
        if rms >= 2 * config.MAX_RMS_INTRINSIC_PX:      # f fija: se tolera un poco más
            problems.insert(0, f"RMS de {rms:.2f} px con f fija (criterio: menos de "
                               f"{2 * config.MAX_RMS_INTRINSIC_PX} px)")
        self.lens_model = f"f fijada con la distancia a la pared ({distance_m:.3f} m)"
        self.intrinsic_report = IntrinsicReport(len(img_pts), len(img_pts), float(rms), K,
                                                self.dist, per_view, not problems, problems)
        return self.intrinsic_report

    def calibrate_diameter(self, measurements):
        """Ajuste del Entregable 4 para el modo 3d.

        La segmentación pierde el borde oscuro de la pelota, así que el
        diámetro medido sale menor que el real. Con la pelota apoyada en
        puntos conocidos del plano (z = radio) se obtiene la corrección
        δ = d_esperado - d_medido, en píxeles.
        `measurements`: lista de (punto_mundo, d_medido_px_ideal).
        """
        R = cv2.Rodrigues(self.rvec)[0]
        fx = self.K[0, 0]
        deltas = []
        for P, d in measurements:
            Zc = (R @ np.asarray(P, float) + self.tvec)[2]
            deltas.append(fx * self.ball_diameter / Zc - d)
        self.diam_offset_px = float(np.mean(deltas))
        return self.diam_offset_px, float(np.std(deltas))

    # ------------------------------------------------------------------
    # Píxeles -> metros
    # ------------------------------------------------------------------
    @staticmethod
    def _apply(H, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        ph = np.column_stack([pts, np.ones(len(pts))]) @ H.T
        return ph[:, :2] / ph[:, 2:3]

    def _apply_h(self, ideal_pts):
        return self._apply(self.H, ideal_pts)

    def camera_center(self):
        R = cv2.Rodrigues(self.rvec)[0]
        return -R.T @ self.tvec

    def px_to_world(self, u, v, d_px=None, mode="plano", z_plane=None):
        """(u, v) en píxeles reales (y diámetro d en píxeles ideales) -> r en m."""
        if z_plane is None:
            z_plane = self.ball_diameter / 2
        ideal = self.undistort_points([[u, v]])[0]
        if mode == "homografia":
            X, Y = self._apply_h(ideal[None])[0]
            return np.array([X, Y, 0.0])
        R = cv2.Rodrigues(self.rvec)[0]
        if mode == "plano":
            ray_c = np.linalg.solve(self.K, [ideal[0], ideal[1], 1.0])
            ray_w = R.T @ ray_c
            C = -R.T @ self.tvec
            s = (z_plane - C[2]) / ray_w[2]
            return C + s * ray_w
        if mode == "3d":
            if not d_px:
                raise ValueError("El modo 3d necesita el diámetro aparente")
            fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
            Zc = fx * self.ball_diameter / (d_px + self.diam_offset_px)   # Ecuación 2
            rc = np.array([(ideal[0] - cx) * Zc / fx, (ideal[1] - cy) * Zc / fy, Zc])
            return R.T @ (rc - self.tvec)                            # Ecuación 3
        raise ValueError(f"Modo desconocido: {mode}")

    def marker_exclusion_mask(self, size, margin=0.5):
        """Máscara (255) de los marcadores con un margen: son negros y una pelota oscura
        se confundiría con ellos."""
        W, H = size
        mask = np.zeros((H, W), np.uint8)
        if self.rvec is None or self.K is None:
            return mask
        for corners in self.marker_world_corners().values():
            c = corners.mean(axis=0)
            big = c + (corners - c) * (1 + 2 * margin)
            px = self.world_to_px(big).astype(np.int32)
            cv2.fillConvexPoly(mask, px, 255)
        return mask

    def world_to_px(self, pts):
        """Proyección de puntos del mundo a píxeles reales (para dibujar)."""
        img, _ = cv2.projectPoints(np.asarray(pts, float).reshape(-1, 1, 3), self.rvec,
                                   self.tvec, self.K, self.dist)
        return img.reshape(-1, 2)

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------
    def save(self, path):
        data = {"K": self.K.tolist(), "dist": self.dist.tolist()}
        if self.size:
            data["size"] = list(self.size)
        if self.H is not None:
            data.update(H=self.H.tolist(), rvec=self.rvec.tolist(), tvec=self.tvec.tolist(),
                        scale_mm_per_px=self.scale_mm_per_px, diam_offset_px=self.diam_offset_px)
        if self.intrinsic_report:
            data["rms_px"] = self.intrinsic_report.rms_px
        data["plano_m"] = [self.plane_w, self.plane_h]
        if self.hsv is not None:
            data["hsv"] = [list(map(int, self.hsv[0])), list(map(int, self.hsv[1]))]
        if self.camera_index is not None:
            data["camara"] = int(self.camera_index)
        if self.camera_resolution is not None:
            data["resolucion"] = list(map(int, self.camera_resolution))
        if self.camera_backend in ("dshow", "msmf"):
            data["sistema"] = self.camera_backend
        data["diametro_pelota_m"] = float(self.ball_diameter)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cal = cls(data["K"], data["dist"])
        cal.size = tuple(data["size"]) if "size" in data else None
        if "plano_m" in data:
            cal.plane_w, cal.plane_h = map(float, data["plano_m"])
        if "hsv" in data:
            cal.hsv = (tuple(data["hsv"][0]), tuple(data["hsv"][1]))
        cal.camera_index = data.get("camara")
        cal.camera_resolution = tuple(data["resolucion"]) if "resolucion" in data else None
        cal.camera_backend = data.get("sistema")
        cal.ball_diameter = float(data.get("diametro_pelota_m", config.BALL_DIAMETER))
        if "H" in data:
            cal.H = np.array(data["H"])
            cal.rvec = np.array(data["rvec"])
            cal.tvec = np.array(data["tvec"])
            cal.scale_mm_per_px = data.get("scale_mm_per_px")
            cal.diam_offset_px = data.get("diam_offset_px", 0.0)
        return cal
