"""Estimación de r(t), v(t) y a(t) (Entregable 3, secciones 3.4 y 3.5).

- `Kinematics`: filtro de Kalman de aceleración constante, uno por eje, con
  el intervalo Δt_k real entre cuadros (Ecuaciones 4 y 5).
- `finite_differences`: derivadas numéricas directas (Ecuación 8), solo para
  comparar: amplifican el ruido según la Ecuación 9.
- `local_poly_derivatives`: Savitzky–Golay generalizado (ajuste polinomial
  local con los tiempos reales) para el análisis fuera de línea.
"""
import numpy as np

from .config import KalmanParams


class Kinematics:
    def __init__(self, params: KalmanParams | None = None):
        self.p = params or KalmanParams()
        self.reset()

    def reset(self):
        self.x = None                  # (3 ejes, 3 estados: posición, velocidad, aceleración)
        self.P = None                  # (3, 3, 3)
        self.t = None
        self.n_updates = 0

    @property
    def initialized(self):
        return self.x is not None

    def _F_Q(self, dt):
        F = np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]])
        q = self.p.jerk_psd
        Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                          [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                          [dt ** 3 / 6, dt ** 2 / 2, dt]])
        return F, Q

    def predict(self, t):
        """Lleva el estado al tiempo t (Ecuación 4)."""
        dt = t - self.t
        if dt <= 0:
            return
        F, Q = self._F_Q(dt)
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def correct(self, z, sigma=None):
        """Corrección con la posición medida z (Ecuación 5)."""
        sig = np.broadcast_to(self.p.meas_sigma if sigma is None else sigma, (3,))
        Hm = np.array([1.0, 0.0, 0.0])
        for i in range(3):
            S = Hm @ self.P[i] @ Hm + sig[i] ** 2
            Kg = self.P[i] @ Hm / S
            self.x[i] = self.x[i] + Kg * (z[i] - self.x[i, 0])
            self.P[i] = (np.eye(3) - np.outer(Kg, Hm)) @ self.P[i]
        self.n_updates += 1

    def update(self, t, z=None, sigma=None):
        """Un ciclo por cuadro. Sin medición (z = None) solo predice.

        Devuelve (r, v, a) o None si aún no hay estado.
        """
        if not self.initialized:
            if z is None:
                return None
            p = self.p
            self.x = np.zeros((3, 3))
            self.x[:, 0] = z
            self.P = np.tile(np.diag([p.init_pos_sigma ** 2, p.init_vel_sigma ** 2,
                                      p.init_acc_sigma ** 2]), (3, 1, 1))
            self.t = t
            self.n_updates = 1
        else:
            self.predict(t)
            if z is not None:
                self.correct(np.asarray(z, float), sigma)
        return self.x[:, 0].copy(), self.x[:, 1].copy(), self.x[:, 2].copy()

    def predict_position(self, t):
        """Posición esperada en t sin modificar el estado (para la ventana ROI)."""
        dt = t - self.t
        F, _ = self._F_Q(max(dt, 0.0))
        return (self.x @ F.T)[:, 0]

    def position_sigma(self, t=None):
        """Incertidumbre (1σ) de la posición; con t, la de la predicción en t."""
        if t is None or t <= self.t:
            return np.sqrt(np.array([self.P[i, 0, 0] for i in range(3)]))
        F, Q = self._F_Q(t - self.t)
        return np.sqrt(np.array([(F @ self.P[i] @ F.T + Q)[0, 0] for i in range(3)]))


def finite_differences(t, r):
    """v por diferencia hacia atrás y a por diferencia central de 2.º orden
    para muestreo irregular (Ecuación 8 con Δt variable)."""
    t = np.asarray(t, float)
    r = np.asarray(r, float)
    v = np.full_like(r, np.nan)
    a = np.full_like(r, np.nan)
    h = np.diff(t)[:, None]
    v[1:] = np.diff(r, axis=0) / h
    h1, h2 = h[:-1], h[1:]
    a[1:-1] = 2 * ((r[2:] - r[1:-1]) / h2 - (r[1:-1] - r[:-2]) / h1) / (h1 + h2)
    return v, a


def local_poly_derivatives(t, r, window=7, deg=3):
    """Savitzky–Golay generalizado: en cada punto ajusta un polinomio de grado
    `deg` a los `window` puntos más cercanos (con sus tiempos reales) y evalúa
    la posición, la velocidad y la aceleración en ese instante."""
    t = np.asarray(t, float)
    r = np.asarray(r, float)
    n = len(t)
    rs, vs, as_ = (np.full_like(r, np.nan) for _ in range(3))
    if n < deg + 1:
        return rs, vs, as_
    w = min(window, n)
    half = w // 2
    for i in range(n):
        j0 = min(max(i - half, 0), n - w)
        tt = t[j0:j0 + w] - t[i]
        A = np.vander(tt, deg + 1, increasing=True)          # 1, τ, τ², τ³
        coef, *_ = np.linalg.lstsq(A, r[j0:j0 + w], rcond=None)
        rs[i], vs[i], as_[i] = coef[0], coef[1], 2 * coef[2]
    return rs, vs, as_
