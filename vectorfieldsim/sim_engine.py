"""Motor de simulación (Entregable 3, sección 4).

Integra a(t) = [F_viento(r) + F_gravedad] / m con velocity Verlet a paso
fijo Δt = 1/120 s y ofrece la trayectoria teórica de referencia:
analítica cuando la fuerza es constante y `solve_ivp` (RK45) en otro caso.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from . import config
from .fields import VectorField, GravityField, SumField


@dataclass
class SimState:
    t: float
    r: np.ndarray
    v: np.ndarray
    a: np.ndarray


def in_domain(r, margin=0.0):
    """True si r está dentro de la caja 1.00 × 0.56 × 0.20 m."""
    return (-margin <= r[0] <= config.PLANE_W + margin and
            -margin <= r[1] <= config.PLANE_H + margin and
            0.0 <= r[2] <= config.DOMAIN_DEPTH + margin)


class SimEngine:
    def __init__(self, wind: VectorField | None, mass=config.BALL_MASS,
                 g=config.G_STANDARD, r0=(0.1, 0.1, 0.02), v0=(1.5, 2.0, 0.0),
                 dt=config.SIM_DT):
        self.mass = float(mass)
        self.gravity = GravityField(mass, g)
        self.wind = wind
        self.field = SumField(wind, self.gravity) if wind is not None else self.gravity
        self.dt = float(dt)
        self.r0 = np.asarray(r0, float)
        self.v0 = np.asarray(v0, float)
        self.reset()

    def set_params(self, wind="sin cambio", g=None, mass=None):
        """Cambia campo, g o masa en vivo; el estado (r, v) se conserva."""
        if mass is not None:
            self.mass = float(mass)
        if g is not None or mass is not None:
            self.gravity = GravityField(self.mass, self.gravity.g if g is None else g)
        if wind != "sin cambio":
            self.wind = wind
        self.field = SumField(self.wind, self.gravity) if self.wind is not None else self.gravity
        self.a = self.acceleration(self.r)

    # -- dinámica --------------------------------------------------------
    def acceleration(self, r):
        return self.field.force(r) / self.mass

    def reset(self):
        self.t = 0.0
        self.r = self.r0.copy()
        self.v = self.v0.copy()
        self.a = self.acceleration(self.r)
        self.running = True
        self.impact = None

    def step(self):
        """Un paso de velocity Verlet (Ecuaciones 13 y 14 del Entregable 3)."""
        if not self.running:
            return self.state()
        dt = self.dt
        r_new = self.r + self.v * dt + 0.5 * self.a * dt * dt
        a_new = self.acceleration(r_new)
        v_new = self.v + 0.5 * (self.a + a_new) * dt
        self.t += dt
        self.r, self.v, self.a = r_new, v_new, a_new
        if not in_domain(self.r):
            self.running = False
            self.impact = (self.t, self.r.copy())
        return self.state()

    def state(self):
        return SimState(self.t, self.r.copy(), self.v.copy(), self.a.copy())

    def state_at(self, t):
        """Estado exacto en un tiempo arbitrario t (para cuadros de cámara).

        Avanza con Verlet hasta el último paso previo a t y completa el
        intervalo restante con un subpaso de Verlet de duración (t - t_k).
        """
        if t < self.t - self.dt:
            self.reset()
        while self.running and self.t + self.dt <= t + 1e-12:
            self.step()
        tau = t - self.t                 # puede ser ligeramente negativo (< Δt)
        if abs(tau) <= 1e-12:
            return self.state()
        r = self.r + self.v * tau + 0.5 * self.a * tau * tau
        a = self.acceleration(r)
        v = self.v + 0.5 * (self.a + a) * tau
        return SimState(t, r, v, a)

    def run(self, t_max=3.0):
        self.reset()
        out = [self.state()]
        while self.running and self.t < t_max:
            out.append(self.step())
        return out

    # -- referencia teórica ----------------------------------------------
    def theoretical(self, t):
        """Posición, velocidad y aceleración teóricas en los tiempos t."""
        t = np.atleast_1d(np.asarray(t, float))
        if self.field.is_constant():
            a = self.acceleration(self.r0)
            r = self.r0 + np.outer(t, self.v0) + 0.5 * np.outer(t ** 2, a)
            v = self.v0 + np.outer(t, a)
            acc = np.tile(a, (len(t), 1))
            return r, v, acc

        def rhs(_, y):
            return np.concatenate([y[3:], self.acceleration(y[:3])])

        order = np.argsort(t)
        ts = t[order]
        sol = solve_ivp(rhs, (0.0, max(ts[-1], 1e-9)), np.concatenate([self.r0, self.v0]),
                        method="RK45", t_eval=ts, rtol=1e-9, atol=1e-12)
        y = np.empty((len(t), 6))
        y[order] = sol.y.T
        acc = np.array([self.acceleration(p) for p in y[:, :3]])
        return y[:, :3], y[:, 3:], acc
