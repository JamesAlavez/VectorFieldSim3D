"""Campos vectoriales de fuerza (Entregable 3, Tabla 6).

Cada campo entrega la fuerza F(r) en newtons, su divergencia ∇·F y su
rotacional ∇×F evaluados en un punto r = (x, y, z). Las expresiones son
analíticas; `numeric_div_curl` sirve para verificarlas con diferencias
centrales.
"""
from abc import ABC, abstractmethod
import numpy as np

from . import config


class VectorField(ABC):
    name = "campo"

    @abstractmethod
    def force(self, r: np.ndarray) -> np.ndarray:
        """Fuerza F(r) en N."""

    @abstractmethod
    def divergence(self, r: np.ndarray) -> float:
        """∇·F en N/m."""

    @abstractmethod
    def curl(self, r: np.ndarray) -> np.ndarray:
        """∇×F en N/m."""

    def is_constant(self) -> bool:
        return False

    def __add__(self, other):
        return SumField(self, other)


class SumField(VectorField):
    """Superposición de campos: F = F1 + F2 (principio de superposición)."""

    def __init__(self, *fields):
        self.fields = []
        for f in fields:
            self.fields.extend(f.fields if isinstance(f, SumField) else [f])
        self.name = " + ".join(f.name for f in self.fields)

    def force(self, r):
        return sum(f.force(r) for f in self.fields)

    def divergence(self, r):
        return float(sum(f.divergence(r) for f in self.fields))

    def curl(self, r):
        return sum(f.curl(r) for f in self.fields)

    def is_constant(self):
        return all(f.is_constant() for f in self.fields)


class ConstantField(VectorField):
    """Viento uniforme F = ⟨a, b, c⟩."""
    name = "constante"

    def __init__(self, a=0.0, b=0.0, c=0.0):
        self.F = np.array([a, b, c], dtype=float)

    @classmethod
    def from_polar(cls, magnitude, theta_deg):
        """Viento horizontal: θ medido en el plano XZ desde +X hacia +Z."""
        th = np.radians(theta_deg)
        return cls(magnitude * np.cos(th), 0.0, magnitude * np.sin(th))

    def force(self, r):
        return self.F.copy()

    def divergence(self, r):
        return 0.0

    def curl(self, r):
        return np.zeros(3)

    def is_constant(self):
        return True


class VortexField(VectorField):
    """Remolino F = k⟨-(y - y0), x - x0, 0⟩ alrededor del eje paralelo a z."""
    name = "remolino"

    def __init__(self, k, center=(0.5, 0.28, 0.02)):
        self.k = float(k)
        self.c = np.asarray(center, dtype=float)

    def force(self, r):
        d = np.asarray(r, float) - self.c
        return self.k * np.array([-d[1], d[0], 0.0])

    def divergence(self, r):
        return 0.0

    def curl(self, r):
        return np.array([0.0, 0.0, 2 * self.k])


class SourceField(VectorField):
    """Fuente (k > 0) o sumidero (k < 0): F = k⟨x - x0, y - y0, z - z0⟩."""
    name = "fuente"

    def __init__(self, k, center=(0.5, 0.28, 0.02)):
        self.k = float(k)
        self.c = np.asarray(center, dtype=float)

    def force(self, r):
        return self.k * (np.asarray(r, float) - self.c)

    def divergence(self, r):
        return 3 * self.k

    def curl(self, r):
        return np.zeros(3)


class ShearField(VectorField):
    """Cizalladura F = ⟨k·y, 0, 0⟩: viento que crece con la altura."""
    name = "cizalladura"

    def __init__(self, k):
        self.k = float(k)

    def force(self, r):
        return np.array([self.k * r[1], 0.0, 0.0])

    def divergence(self, r):
        return 0.0

    def curl(self, r):
        return np.array([0.0, 0.0, -self.k])


class GravityField(VectorField):
    """Peso F = ⟨0, -m·g, 0⟩ (siempre activo)."""
    name = "gravedad"

    def __init__(self, mass=config.BALL_MASS, g=config.G_STANDARD):
        self.mass = float(mass)
        self.g = float(g)

    def force(self, r):
        return np.array([0.0, -self.mass * self.g, 0.0])

    def divergence(self, r):
        return 0.0

    def curl(self, r):
        return np.zeros(3)

    def is_constant(self):
        return True


FIELD_TYPES = {
    "Constante": ConstantField,
    "Remolino": VortexField,
    "Fuente": SourceField,
    "Cizalladura": ShearField,
}


def numeric_div_curl(field: VectorField, r, h=1e-4):
    """Divergencia y rotacional por diferencias centrales (verificación)."""
    r = np.asarray(r, float)
    J = np.zeros((3, 3))            # J[i, j] = ∂F_i / ∂x_j
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        J[:, j] = (field.force(r + e) - field.force(r - e)) / (2 * h)
    div = np.trace(J)
    curl = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    return div, curl
