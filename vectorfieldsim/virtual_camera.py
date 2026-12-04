"""Cámara virtual: genera los cuadros sintéticos del modo simulación.

Ajuste respecto al diseño del Entregable 3: en lugar de dibujar la escena
con Pygame en vista ortogonal, el cuadro se forma proyectando la escena 3D
con un modelo de cámara estenopeica con distorsión de lente (los mismos K y
coeficientes que estima la calibración). Así el modo simulación ejercita
toda la cadena real: corrección de lente, perspectiva, desenfoque por
movimiento, ruido del sensor y fluctuación de las marcas de tiempo.
"""
import numpy as np
import cv2

from . import config


def default_intrinsics():
    """Cámara web 720p con campo de visión horizontal de unos 62°."""
    K = np.array([[1065.0, 0.0, 636.5],
                  [0.0, 1063.0, 361.8],
                  [0.0, 0.0, 1.0]])
    dist = np.array([-0.118, 0.062, 0.0004, -0.0003, 0.0])
    return K, dist


def look_at_pose(cam_pos, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """Pose (rvec, tvec) de una cámara en `cam_pos` que mira hacia -Z del mundo.

    Los ángulos introducen la pequeña desalineación de un montaje real.
    """
    R0 = np.diag([1.0, -1.0, -1.0])            # mundo -> cámara (x, -y, -z)
    rx = cv2.Rodrigues(np.radians([pitch_deg, 0, 0]))[0]
    ry = cv2.Rodrigues(np.radians([0, yaw_deg, 0]))[0]
    rz = cv2.Rodrigues(np.radians([0, 0, roll_deg]))[0]
    R = rz @ rx @ ry @ R0
    t = -R @ np.asarray(cam_pos, float)
    return cv2.Rodrigues(R)[0].ravel(), t


class VirtualCamera:
    def __init__(self, K=None, dist=None, rvec=None, tvec=None,
                 size=(config.FRAME_W, config.FRAME_H), noise_sigma=2.5,
                 ball_bgr=(18, 110, 245), seed=0, plane_size=None):
        if K is None:
            K, dist = default_intrinsics()
        self.plane_w, self.plane_h = plane_size or (config.PLANE_W, config.PLANE_H)
        if rvec is None:
            dist_cam = config.CAMERA_DISTANCE * max(self.plane_w / config.PLANE_W,
                                                    self.plane_h / config.PLANE_H)
            rvec, tvec = look_at_pose((self.plane_w / 2, self.plane_h / 2, dist_cam),
                                      yaw_deg=1.2, pitch_deg=-0.8, roll_deg=0.6)
        self.K = np.asarray(K, float)
        self.dist = np.asarray(dist, float)
        self.rvec = np.asarray(rvec, float)
        self.tvec = np.asarray(tvec, float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.W, self.H = size
        # la imagen ideal se dibuja con un margen: con distorsión de barril, las
        # esquinas del cuadro real ven puntos que caen fuera de 1280 × 720
        self.pad = 160
        self.Kp = self.K.copy()
        self.Kp[0, 2] += self.pad
        self.Kp[1, 2] += self.pad
        self.Wp, self.Hp = self.W + 2 * self.pad, self.H + 2 * self.pad
        self.noise_sigma = noise_sigma
        self.ball_bgr = np.array(ball_bgr, float)
        self.rng = np.random.default_rng(seed)
        self._build_distortion_maps()
        self._vignette = self._make_vignette()
        self._board_cache = None

    # -- utilidades geométricas -----------------------------------------
    def _build_distortion_maps(self):
        """Mapa píxel distorsionado -> píxel ideal para aplicar la distorsión."""
        u, v = np.meshgrid(np.arange(self.W, dtype=np.float32),
                           np.arange(self.H, dtype=np.float32))
        pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
        ideal = cv2.undistortPoints(pts, self.K, self.dist, P=self.Kp)   # con margen
        self.map_x = ideal[:, 0, 0].reshape(self.H, self.W).astype(np.float32)
        self.map_y = ideal[:, 0, 1].reshape(self.H, self.W).astype(np.float32)

    def _make_vignette(self):
        u, v = np.meshgrid(np.linspace(-1, 1, self.W), np.linspace(-1, 1, self.H))
        return (1.0 - 0.12 * (u ** 2 + v ** 2))[..., None]

    def project(self, pts_world):
        """Proyección con distorsión (píxeles reales de la cámara)."""
        pts = np.asarray(pts_world, float).reshape(-1, 1, 3)
        img, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, self.dist)
        return img.reshape(-1, 2)

    def to_camera(self, pts_world):
        return (self.R @ np.asarray(pts_world, float).reshape(-1, 3).T).T + self.tvec

    def _noise(self, shape):
        """Ruido gaussiano del sensor (se toma de un banco precalculado)."""
        if getattr(self, "_noise_bank", None) is None or self._noise_bank.shape[1:] != shape:
            self._noise_bank = np.stack([
                self.rng.normal(0, self.noise_sigma, shape).astype(np.float32)
                for _ in range(6)])
        k = self.rng.integers(len(self._noise_bank))
        dy, dx = self.rng.integers(0, 64, 2)
        return np.roll(self._noise_bank[k], (dy, dx), axis=(0, 1))

    def _finish(self, ideal_bgr, blur=0.6):
        """Distorsión de lente, desenfoque óptico, viñeteo y ruido del sensor."""
        img = cv2.remap(ideal_bgr, self.map_x, self.map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)        # ya es de W × H
        if blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), blur)
        img = img.astype(np.float32) * self._vignette
        img += self._noise(img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    # -- escena del plano de pruebas -------------------------------------
    def _board_texture(self, px_per_m=1200, margin=0.07):
        """Tablero negro mate con los cuatro marcadores ArUco."""
        if self._board_cache is not None:
            return self._board_cache
        W = self.plane_w + 2 * margin
        H = self.plane_h + 2 * margin
        tw, th = int(round(W * px_per_m)), int(round(H * px_per_m))
        rng = np.random.default_rng(1)
        tex = np.full((th, tw, 3), 28, np.float32)
        tex += rng.normal(0, 3, (th, tw, 1))                  # textura mate
        # línea gris que delimita el área de trabajo
        p0 = (int(margin * px_per_m), int(margin * px_per_m))
        p1 = (int((margin + self.plane_w) * px_per_m), int((margin + self.plane_h) * px_per_m))
        cv2.rectangle(tex, p0, p1, (70, 70, 70), 2)
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
        ms = int(round(config.MARKER_SIZE * px_per_m))
        quiet = int(round(0.012 * px_per_m))
        for mid, (X, Y, _) in zip(config.MARKER_IDS,
                                  config.world_plane_corners(self.plane_w, self.plane_h)):
            # el píxel i cubre [i, i+1)/px_per_m: los bordes caen en coordenadas exactas
            cx = int(round((X + margin) * px_per_m))
            cy = int(round((H - (Y + margin)) * px_per_m))
            x0, y0 = cx - ms // 2, cy - ms // 2
            tex[y0 - quiet:y0 + ms + quiet, x0 - quiet:x0 + ms + quiet] = 235
            mk = cv2.aruco.generateImageMarker(d, mid, ms).astype(np.float32)
            mk = 20 + mk * (225 / 255)
            tex[y0:y0 + ms, x0:x0 + ms] = mk[..., None]
        # textura (px) -> mundo (m) sobre z = 0; el centro del píxel i está en i + 0.5
        T = np.array([[1 / px_per_m, 0, 0.5 / px_per_m - margin],
                      [0, -1 / px_per_m, H - margin - 0.5 / px_per_m],
                      [0, 0, 1]])
        self._board_cache = (np.clip(tex, 0, 255).astype(np.uint8), T)
        return self._board_cache

    def _plane_homography(self, T):
        """Homografía textura -> imagen ideal: K [r1 r2 t] T."""
        M = np.column_stack([self.R[:, 0], self.R[:, 1], self.tvec])
        return self.Kp @ M @ T

    def _draw_ball(self, ideal, centers_world, radius=config.BALL_DIAMETER / 2, ss=3):
        """Dibuja la pelota (trazado de rayos sobre una esfera) con desenfoque
        por movimiento: promedia las posiciones de `centers_world`."""
        Kinv = np.linalg.inv(self.Kp)
        cams = self.to_camera(centers_world)
        u_all, v_all = [], []
        for Cc in cams:
            uvw = self.Kp @ Cc
            u_all.append(uvw[0] / uvw[2])
            v_all.append(uvw[1] / uvw[2])
        rad_px = self.K[0, 0] * radius / cams[:, 2].min()
        x0 = int(max(min(u_all) - rad_px - 4, 0))
        x1 = int(min(max(u_all) + rad_px + 4, self.Wp - 1))
        y0 = int(max(min(v_all) - rad_px - 4, 0))
        y1 = int(min(max(v_all) + rad_px + 4, self.Hp - 1))
        if x1 <= x0 or y1 <= y0:
            return ideal
        bg = ideal[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
        hh, ww = bg.shape[:2]
        us = x0 + (np.arange(ww * ss) + 0.5) / ss - 0.5
        vs = y0 + (np.arange(hh * ss) + 0.5) / ss - 0.5
        U, V = np.meshgrid(us, vs)
        rays = Kinv @ np.stack([U.ravel(), V.ravel(), np.ones(U.size)])
        rays /= np.linalg.norm(rays, axis=0)
        acc = np.zeros_like(bg)
        for Cc in cams:
            b = rays.T @ Cc
            disc = b ** 2 - (Cc @ Cc - radius ** 2)
            hit = disc >= 0
            s = b - np.sqrt(np.where(hit, disc, 0))
            P = rays * s
            n = (P - Cc[:, None]) / radius
            lam = np.clip(-(n * rays).sum(axis=0), 0, 1)       # luz desde la cámara
            shade = 0.62 + 0.38 * lam
            col = np.where(hit[:, None], shade[:, None] * self.ball_bgr[None, :], np.nan)
            col = col.reshape(hh * ss, ww * ss, 3)
            cov = hit.reshape(hh * ss, ww * ss).astype(np.float32)
            col = np.nan_to_num(col)
            # submuestreo ss×ss -> 1 píxel
            cov_px = cov.reshape(hh, ss, ww, ss).mean(axis=(1, 3))[..., None]
            col_px = col.reshape(hh, ss, ww, ss, 3).sum(axis=(1, 3)) / (ss * ss)
            acc += col_px + (1 - cov_px) * bg
        ideal[y0:y1 + 1, x0:x1 + 1] = np.clip(acc / len(cams), 0, 255).astype(np.uint8)
        return ideal

    def render_scene(self, ball_centers_world=None, occluded=False):
        """Cuadro del plano de pruebas con la pelota (o sin ella)."""
        if getattr(self, "_scene_bg", None) is None:          # fondo estático en caché
            tex, T = self._board_texture()
            Hm = self._plane_homography(T)
            self._scene_bg = cv2.warpPerspective(
                tex, Hm, (self.Wp, self.Hp), flags=cv2.INTER_AREA,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(45, 45, 45))
        ideal = self._scene_bg.copy()
        if ball_centers_world is not None and not occluded:
            ideal = self._draw_ball(ideal, np.atleast_2d(ball_centers_world))
        return self._finish(ideal)

    # -- tablero de ajedrez para la calibración intrínseca ----------------
    def render_chessboard(self, rvec_b, tvec_b, inner=config.CHESS_INNER,
                          square=config.CHESS_SQUARE, px_per_m=4000):
        """Vista del tablero (coordenadas del tablero en m) en la pose dada."""
        cols, rows = inner[0] + 1, inner[1] + 1
        pad = 1.0                                   # margen blanco en cuadros
        tw = int((cols + 2 * pad) * square * px_per_m)
        th = int((rows + 2 * pad) * square * px_per_m)
        tex = np.full((th, tw, 3), 225, np.uint8)
        sq = square * px_per_m
        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 0:
                    x0 = int((pad + j) * sq)
                    y0 = int((pad + i) * sq)
                    tex[y0:int(y0 + sq), x0:int(x0 + sq)] = 25
        # textura -> coordenadas del tablero, origen en la primera esquina interna
        T = np.array([[1 / px_per_m, 0, -(pad + 1) * square],
                      [0, 1 / px_per_m, -(pad + 1) * square],
                      [0, 0, 1]])
        R = cv2.Rodrigues(np.asarray(rvec_b, float))[0]
        Hm = self.Kp @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec_b, float)]) @ T
        ideal = cv2.warpPerspective(tex, Hm, (self.Wp, self.Hp), flags=cv2.INTER_AREA,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(110, 105, 100))
        return self._finish(ideal, blur=0.8)

    def chessboard_corners_true(self, rvec_b, tvec_b, inner=config.CHESS_INNER,
                                square=config.CHESS_SQUARE):
        obj = chessboard_object_points(inner, square)
        img, _ = cv2.projectPoints(obj, np.asarray(rvec_b, float), np.asarray(tvec_b, float),
                                   self.K, self.dist)
        return img.reshape(-1, 2)


def chessboard_object_points(inner=config.CHESS_INNER, square=config.CHESS_SQUARE):
    obj = np.zeros((inner[0] * inner[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:inner[0], 0:inner[1]].T.reshape(-1, 2) * square
    return obj


class FrameClock:
    """Marcas de tiempo de una cámara USB: 30 fps nominales, fluctuación
    gaussiana y cuadros perdidos ocasionales."""

    def __init__(self, fps=config.FPS, jitter_s=0.002, drop_prob=0.01, seed=0):
        self.period = 1.0 / fps
        self.jitter = jitter_s
        self.drop = drop_prob
        self.rng = np.random.default_rng(seed)

    def times(self, t_end):
        n = int(np.floor(t_end / self.period)) + 1
        t = np.arange(n) * self.period + self.rng.normal(0, self.jitter, n)
        t[0] = 0.0
        keep = self.rng.random(n) >= self.drop
        keep[0] = True
        return np.sort(np.clip(t[keep], 0, None))
