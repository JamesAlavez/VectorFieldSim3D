"""Registro de datos (Entregable 3, Tabla 3) y métricas contra la teoría."""
import csv
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import numpy as np


@dataclass
class Sample:
    t: float
    u: float = np.nan
    v: float = np.nan
    d: float = np.nan
    x: float = np.nan
    y: float = np.nan
    z: float = np.nan
    vx: float = np.nan
    vy: float = np.nan
    vz: float = np.nan
    ax: float = np.nan
    ay: float = np.nan
    az: float = np.nan
    x_teo: float = np.nan
    y_teo: float = np.nan
    z_teo: float = np.nan
    vx_teo: float = np.nan
    vy_teo: float = np.nan
    vz_teo: float = np.nan
    ax_teo: float = np.nan
    ay_teo: float = np.nan
    az_teo: float = np.nan
    x_med: float = np.nan     # medición cruda (antes del filtro de Kalman)
    y_med: float = np.nan
    z_med: float = np.nan
    detectada: bool = False
    fuente: str = ""
    ms: float = np.nan        # tiempo de procesamiento del cuadro


COLUMNS = [f.name for f in fields(Sample)]


class DataLogger:
    def __init__(self):
        self.samples: list[Sample] = []

    def append(self, s: Sample):
        self.samples.append(s)

    def clear(self):
        self.samples.clear()

    def __len__(self):
        return len(self.samples)

    def col(self, *names):
        arr = np.array([[getattr(s, n) for n in names] for s in self.samples], float)
        return arr[:, 0] if len(names) == 1 else arr

    def set_theory(self, r, v, a):
        for s, ri, vi, ai in zip(self.samples, r, v, a):
            s.x_teo, s.y_teo, s.z_teo = ri
            s.vx_teo, s.vy_teo, s.vz_teo = vi
            s.ax_teo, s.ay_teo, s.az_teo = ai

    def to_csv(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            for s in self.samples:
                row = asdict(s)
                for k, val in row.items():
                    if isinstance(val, float):
                        row[k] = "" if np.isnan(val) else f"{val:.6f}"
                w.writerow(row)
        return path

    def rmse(self, kind="r", axes=(0, 1), skip=0, only_detected=False):
        """RMSE (Ecuación 16) entre lo estimado y lo teórico.

        kind: "r" posición filtrada, "m" medición cruda, "v" velocidad, "a" aceleración.
        axes: ejes que entran en la norma (por defecto x, y del plano).
        """
        names = {"r": ("x", "y", "z"), "m": ("x_med", "y_med", "z_med"),
                 "v": ("vx", "vy", "vz"), "a": ("ax", "ay", "az")}[kind]
        teo = {"r": ("x_teo", "y_teo", "z_teo"), "m": ("x_teo", "y_teo", "z_teo"),
               "v": ("vx_teo", "vy_teo", "vz_teo"), "a": ("ax_teo", "ay_teo", "az_teo")}[kind]
        est = self.col(*names)[skip:][:, axes]
        ref = self.col(*teo)[skip:][:, axes]
        mask = ~np.isnan(est).any(axis=1) & ~np.isnan(ref).any(axis=1)
        if only_detected:
            mask &= np.array([s.detectada for s in self.samples][skip:])
        if not mask.any():
            return np.nan
        err = est[mask] - ref[mask]
        return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))


def rmse_arrays(est, ref):
    est = np.asarray(est, float)
    ref = np.asarray(ref, float)
    mask = ~np.isnan(est).any(axis=1) & ~np.isnan(ref).any(axis=1)
    if not mask.any():
        return np.nan
    return float(np.sqrt(np.mean(np.sum((est[mask] - ref[mask]) ** 2, axis=1))))
