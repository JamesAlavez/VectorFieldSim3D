"""Pruebas del Entregable 4: calibración, primeras trayectorias y registro de datos.

Ejecuta todo en modo simulación (cámara virtual) y escribe en `resultados/`:
    datos/*.csv          registros cuadro por cuadro (Tabla 3 del Entregable 3)
    figuras/*.png        figuras para la memoria
    resumen.json         todas las cifras que cita la memoria

Uso:  python -m vectorfieldsim experimentos [--salida resultados]
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config
from .app_controller import random_board_poses
from .calibration import Calibration
from .config import KalmanParams
from .fields import (ConstantField, VortexField, SourceField, ShearField, GravityField,
                     numeric_div_curl)
from .kinematics import Kinematics, finite_differences, local_poly_derivatives
from .logger import DataLogger, rmse_arrays
from .pipeline import VisionPipeline, annotate_frame
from .sim_engine import SimEngine
from .sources import SimSource
from .virtual_camera import VirtualCamera, FrameClock, chessboard_object_points
from .vision import ColorTracker, ideal_diameter

# Paleta (azul = medido / Kalman, naranja = diferencias finitas, aqua = Savitzky–Golay)
C_MED = "#2a78d6"
C_FD = "#eb6834"
C_SG = "#1baf7a"
C_TEO = "#52514e"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#a3a29c",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})


@dataclass
class Trajectory:
    key: str
    name: str
    wind: object
    r0: tuple
    v0: tuple
    g: float = config.G_STANDARD
    mode: str = "plano"
    occlusions: tuple = ()
    axes: tuple = (0, 1)
    note: str = ""


def trajectories():
    m = config.BALL_MASS
    return [
        Trajectory("T1", "Tiro parabólico (solo gravedad)", None,
                   (0.08, 0.06, 0.02), (1.3, 3.0, 0.0),
                   note="a teórica constante: (0, -9.81) m/s²"),
        Trajectory("T2", "Gravedad + viento constante", ConstantField(0.006, 0, 0),
                   (0.06, 0.06, 0.02), (0.4, 3.0, 0.0),
                   note="F_v = 0.006 N en +x: a_x = 2.22 m/s²"),
        Trajectory("T3", "Sumidero + remolino (órbita en espiral)",
                   SourceField(-0.06, (0.5, 0.28, 0.02)) + VortexField(0.003, (0.5, 0.28, 0.02)),
                   (0.65, 0.207, 0.02), (0.0, 0.71, 0.0), g=1.62,
                   note="k = -0.06 N/m y 0.003 N/m, gravedad lunar; aceleración variable"),
        Trajectory("T4", "Sumidero + gravedad lunar (oscilador)", SourceField(-0.06, (0.5, 0.28, 0.02)),
                   (0.30, 0.37, 0.02), (0.0, 0.3, 0.0), g=1.62,
                   note="k = -0.06 N/m: fuerza restauradora, periodo 1.33 s"),
        Trajectory("T5", "Cizalladura + gravedad", ShearField(0.04),
                   (0.06, 0.04, 0.02), (0.5, 2.8, 0.0),
                   note="F_x = 0.04·y N: el empuje crece con la altura"),
        Trajectory("T6", "Gravedad + viento con componente z (modo 3D)",
                   ConstantField(0.004, 0, 0.0030), (0.08, 0.06, 0.03), (1.4, 3.0, 0.10),
                   mode="3d", axes=(0, 1, 2),
                   note="La pelota se acerca a la cámara: prueba del modo 3D experimental"),
        Trajectory("T7", "T2 con oclusión de 0.15 s", ConstantField(0.006, 0, 0),
                   (0.06, 0.06, 0.02), (0.4, 3.0, 0.0), occlusions=((0.20, 0.35),),
                   note="La pelota se oculta unos 4 cuadros: el filtro sigue con la predicción"),
    ]


# ----------------------------------------------------------------------
# Calibración
# ----------------------------------------------------------------------
def make_grid(nx=7, ny=5):
    return [np.array([X, Y, config.BALL_DIAMETER / 2])
            for Y in np.linspace(0.05, 0.51, ny) for X in np.linspace(0.05, 0.95, nx)]


def exp_calibration(cam, out_fig, seeds=range(5)):
    tr = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR))
    grid = make_grid()
    dets = [tr.detect(cam.render_scene(P[None])) for P in grid]
    bg = cam.render_scene(None)
    pts = np.array([[u, v] for u in np.linspace(0, cam.W - 1, 17) for v in np.linspace(0, cam.H - 1, 9)])
    true_und = Calibration(cam.K, cam.dist).undistort_points(pts)

    def evaluate(cal):
        cal.calibrate_plane(bg)
        e = np.array([(cal.px_to_world(d.u, d.v, mode="plano") - P)[:2]
                      for d, P in zip(dets, grid)]) * 1000
        dd = np.linalg.norm(cal.undistort_points(pts) - true_und, axis=1)
        return float(np.sqrt((e ** 2).sum(1).mean())), float(np.linalg.norm(e, axis=1).max()), float(dd.max())

    variants = [("A", "15 vistas al centro, k3 libre", 15, False, False),
                ("B", "30 vistas al centro, k3 libre", 30, False, False),
                ("C", "15 vistas al centro, k3 = 0", 15, False, True),
                ("D", "20 vistas con esquinas, k3 libre", 20, True, False),
                ("E", "20 vistas con esquinas, k3 = 0", 20, True, True)]
    rows = []
    for key, desc, n, cc, fk in variants:
        res = []
        for seed in seeds:
            poses = random_board_poses(cam, n, seed, cover_corners=cc)
            c = Calibration()
            r = c.calibrate_camera([cam.render_chessboard(*p) for p in poses], fix_k3=fk)
            res.append([r.rms_px, abs(r.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] * 100, *evaluate(c)])
        res = np.array(res)
        rows.append(dict(clave=key, descripcion=desc, vistas=n, rms_px=res[:, 0].mean(),
                         err_fx_pct=res[:, 1].mean(), rejilla_rmse_mm=res[:, 2].mean(),
                         rejilla_max_mm=res[:, 3].mean(), rejilla_max_peor_mm=res[:, 3].max(),
                         distorsion_max_px=res[:, 4].mean()))

    # configuración elegida (E), semilla 3: la que usa el resto de las pruebas
    poses = random_board_poses(cam, 20, 3, cover_corners=True)
    imgs = [cam.render_chessboard(*p) for p in poses]
    cal = Calibration()
    rep = cal.calibrate_camera(imgs, fix_k3=True)
    # figura: una vista con las esquinas detectadas
    k = int(np.argmax(rep.per_view_px)) if rep.per_view_px else 0
    view = imgs[1].copy()
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, config.CHESS_INNER)
    cv2.drawChessboardCorners(view, config.CHESS_INNER, corners, ok)
    cv2.imwrite(str(out_fig / "fig_calibracion_tablero.png"), view)
    mosaic = np.vstack([np.hstack([cv2.resize(imgs[i], (320, 180)) for i in range(j, j + 4)])
                        for j in (0, 4, 8)])
    cv2.imwrite(str(out_fig / "fig_calibracion_vistas.png"), mosaic)

    prep = cal.calibrate_plane(bg)
    # tamaño aparente: pelota apoyada en 5 puntos conocidos del plano
    tr = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR))
    known = [np.array([X, Y, config.BALL_DIAMETER / 2])
             for X, Y in [(0.5, 0.28), (0.25, 0.14), (0.75, 0.14), (0.25, 0.42), (0.75, 0.42)]]
    meas = [(P, ideal_diameter(cal, tr.detect(cam.render_scene(P[None])))) for P in known]
    d_off, d_std = cal.calibrate_diameter(meas)
    # figura: marcadores detectados y ejes del mundo
    vis = bg.copy()
    found = cal.detect_markers(bg)
    ids = np.array(sorted(found))
    cv2.aruco.drawDetectedMarkers(vis, [found[i].reshape(1, 4, 2).astype(np.float32) for i in ids],
                                  ids.reshape(-1, 1))
    edge = np.concatenate([np.column_stack([np.linspace(0, 1, 50), np.zeros(50)]),
                           np.column_stack([np.ones(30), np.linspace(0, 0.56, 30)]),
                           np.column_stack([np.linspace(1, 0, 50), np.full(50, 0.56)]),
                           np.column_stack([np.zeros(30), np.linspace(0.56, 0, 30)])])
    pc = cal.world_to_px(np.column_stack([edge, np.zeros(len(edge))])).astype(np.int32)
    cv2.polylines(vis, [pc.reshape(-1, 1, 2)], True, (60, 200, 255), 2, cv2.LINE_AA)
    o, ex, ey = cal.world_to_px(np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]], float))
    P = lambda q: (int(round(q[0])), int(round(q[1])))
    cv2.arrowedLine(vis, P(o), P(ex), (40, 40, 230), 4, cv2.LINE_AA, tipLength=0.12)
    cv2.arrowedLine(vis, P(o), P(ey), (60, 180, 40), 4, cv2.LINE_AA, tipLength=0.12)
    cv2.putText(vis, "X", (P(ex)[0] + 8, P(ex)[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 230), 2)
    cv2.putText(vis, "Y", (P(ey)[0] + 10, P(ey)[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 180, 40), 2)
    cv2.imwrite(str(out_fig / "fig_plano_marcadores.png"), vis)

    C_true = -cam.R.T @ cam.tvec
    chosen = dict(K_est=rep.K.tolist(), K_real=cam.K.tolist(), dist_est=rep.dist.tolist(),
                  dist_real=cam.dist.tolist(), rms_px=rep.rms_px, n_vistas=rep.n_used,
                  vista_peor_px=max(rep.per_view_px), vista_mejor_px=min(rep.per_view_px),
                  plano_rms_mm=prep.rms_mm, plano_max_mm=prep.max_mm,
                  escala_mm_px=prep.scale_mm_per_px, ids=prep.ids_found,
                  camara_est=cal.camera_center().tolist(), camara_real=C_true.tolist(),
                  err_camara_mm=float(np.linalg.norm(cal.camera_center() - C_true) * 1000),
                  diam_offset_px=d_off, diam_offset_std_px=d_std,
                  diam_medido_px=float(np.mean([m[1] for m in meas])))
    return cal, rows, chosen


def exp_static_grid(cam, cal, out_fig):
    """Pelota en reposo en 35 puntos conocidos: error por modo de conversión."""
    tr = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR))
    grid = make_grid()
    nodist = Calibration(cal.K, np.zeros(5))
    nodist.calibrate_plane(cam.render_scene(None))
    errs = {"homografia": [], "plano": [], "sin_lente": [], "3d_sin_ajuste": [], "3d": []}
    off = cal.diam_offset_px
    for P in grid:
        img = cam.render_scene(P[None])
        d = tr.detect(img)
        errs["homografia"].append(cal.px_to_world(d.u, d.v, mode="homografia")[:2] - P[:2])
        errs["plano"].append(cal.px_to_world(d.u, d.v, mode="plano")[:2] - P[:2])
        errs["sin_lente"].append(nodist.px_to_world(d.u, d.v, mode="plano")[:2] - P[:2])
        dpx = ideal_diameter(cal, d)
        cal.diam_offset_px = 0.0
        errs["3d_sin_ajuste"].append(cal.px_to_world(d.u, d.v, dpx, mode="3d") - P)
        cal.diam_offset_px = off
        errs["3d"].append(cal.px_to_world(d.u, d.v, dpx, mode="3d") - P)
    out = {}
    for k, e in errs.items():
        e = np.array(e) * 1000
        n = np.linalg.norm(e, axis=1)
        out[k] = dict(rmse_mm=float(np.sqrt((n ** 2).mean())), max_mm=float(n.max()),
                      media_mm=e.mean(0).tolist())
        if k.startswith("3d"):
            out[k]["rmse_z_mm"] = float(np.sqrt((e[:, 2] ** 2).mean()))
            out[k]["media_z_mm"] = float(e[:, 2].mean())
            out[k]["rmse_xy_mm"] = float(np.sqrt((e[:, :2] ** 2).sum(1).mean()))

    # figura: vectores de error (×100) homografía vs plano
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    G = np.array(grid)
    for ax, key, title in [(axs[0], "homografia", "Homografía en z = 0 (diseño)"),
                           (axs[1], "plano", "Rayo al plano z = 20 mm (ajuste)")]:
        e = np.array(errs[key])
        ax.quiver(G[:, 0], G[:, 1], e[:, 0], e[:, 1], angles="xy", scale_units="xy", scale=0.05,
                  color=C_MED, width=0.006)
        ax.scatter(G[:, 0], G[:, 1], s=8, color=C_TEO, zorder=3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 0.60)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\nRMSE {out[key]['rmse_mm']:.2f} mm · máximo {out[key]['max_mm']:.2f} mm",
                     fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.suptitle("El error de paralaje crece hacia los bordes; el ajuste lo elimina "
                 "(flechas ampliadas 20 veces)", x=0.02, ha="left", fontsize=10.5, color=INK)
    fig.savefig(out_fig / "fig_rejilla_errores.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# Trayectorias
# ----------------------------------------------------------------------
def run_trajectory(tj: Trajectory, cam, cal, kparams=None, seed=1, use_roi=True,
                   save_frames_at=None, extra_px_noise=0.0):
    eng = SimEngine(tj.wind, g=tj.g, r0=tj.r0, v0=tj.v0)
    src = SimSource(eng, cam, FrameClock(seed=seed), occlusions=tj.occlusions)
    pipe = VisionPipeline(cal, ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR)), Kinematics(kparams), mode=tj.mode,
                          use_roi=use_roi, source_name="simulacion",
                          extra_px_noise=extra_px_noise, seed=seed)
    log = DataLogger()
    frames = {}
    trail = []
    while True:
        frame, t, truth = src.read()
        if frame is None:
            break
        s = pipe.process(frame, t, truth)
        log.append(s)
        if not np.isnan(s.x):
            trail.append((s.x, s.y, s.z))
        if save_frames_at is not None and len(log) in save_frames_at:
            frames[len(log)] = annotate_frame(frame, pipe, s, list(trail))
    t = log.col("t")
    r_teo, v_teo, a_teo = eng.theoretical(t)
    verlet_r = log.col("x_teo", "y_teo", "z_teo")          # estado del motor (Verlet)
    verlet_dev = float(np.abs(verlet_r - r_teo).max())
    log.set_theory(r_teo, v_teo, a_teo)
    return log, eng, frames, verlet_dev


def method_errors(log, axes, skip=0):
    t = log.col("t")
    med = log.col("x_med", "y_med", "z_med")
    v_teo = log.col("vx_teo", "vy_teo", "vz_teo")
    a_teo = log.col("ax_teo", "ay_teo", "az_teo")
    fd_v, fd_a = finite_differences(t, med)
    _, sg_v, sg_a = local_poly_derivatives(t, med)
    kv = log.col("vx", "vy", "vz")
    ka = log.col("ax", "ay", "az")
    ax = list(axes)
    sl = slice(skip, None)
    return {
        "kalman": dict(v=rmse_arrays(kv[sl][:, ax], v_teo[sl][:, ax]),
                       a=rmse_arrays(ka[sl][:, ax], a_teo[sl][:, ax])),
        "dif_finitas": dict(v=rmse_arrays(fd_v[sl][:, ax], v_teo[sl][:, ax]),
                            a=rmse_arrays(fd_a[sl][:, ax], a_teo[sl][:, ax])),
        "savitzky_golay": dict(v=rmse_arrays(sg_v[sl][:, ax], v_teo[sl][:, ax]),
                               a=rmse_arrays(sg_a[sl][:, ax], a_teo[sl][:, ax])),
    }, dict(fd_v=fd_v, fd_a=fd_a, sg_v=sg_v, sg_a=sg_a)


def summarize(tj, log, verlet_dev):
    det = np.array([s.detectada for s in log.samples])
    ax = list(tj.axes)
    skip = 5                                     # convergencia del filtro
    meth, _ = method_errors(log, tj.axes, skip=skip)
    med = log.col("x_med", "y_med", "z_med")[:, ax]
    teo = log.col("x_teo", "y_teo", "z_teo")[:, ax]
    err_med = np.linalg.norm(med - teo, axis=1) * 1000
    out = dict(clave=tj.key, nombre=tj.name, modo=tj.mode, nota=tj.note,
               cuadros=len(log), detectados=int(det.sum()), duracion_s=float(log.col("t")[-1]),
               rmse_medicion_mm=float(np.sqrt(np.nanmean(err_med ** 2))),
               max_medicion_mm=float(np.nanmax(err_med)),
               rmse_kalman_mm=log.rmse("r", tj.axes) * 1000,
               rmse_v_kalman=meth["kalman"]["v"], rmse_a_kalman=meth["kalman"]["a"],
               rmse_v_fd=meth["dif_finitas"]["v"], rmse_a_fd=meth["dif_finitas"]["a"],
               rmse_v_sg=meth["savitzky_golay"]["v"], rmse_a_sg=meth["savitzky_golay"]["a"],
               rmse_v_kalman_todos=log.rmse("v", tj.axes),
               rmse_a_kalman_todos=log.rmse("a", tj.axes),
               verlet_vs_teoria_m=verlet_dev,
               ms_medio=float(np.nanmean(log.col("ms"))),
               ms_p95=float(np.nanpercentile(log.col("ms"), 95)))
    a_err = np.linalg.norm(log.col("ax", "ay", "az")[:, ax] - log.col("ax_teo", "ay_teo", "az_teo")[:, ax], axis=1)
    bad = np.where(a_err > 1.0)[0]
    k_conv = int(bad[-1] + 1) if len(bad) else 0
    out["convergencia_cuadros"] = k_conv
    out["convergencia_s"] = float(log.col("t")[min(k_conv, len(log) - 1)])
    if tj.mode == "3d":
        z_err = (log.col("z_med") - log.col("z_teo")) * 1000
        out["rmse_z_medicion_mm"] = float(np.sqrt(np.nanmean(z_err ** 2)))
        out["rmse_z_kalman_mm"] = log.rmse("r", (2,)) * 1000
        out["rmse_xy_kalman_mm"] = log.rmse("r", (0, 1)) * 1000
    if tj.occlusions:
        t = log.col("t")
        a, b = tj.occlusions[0]
        occ = (t >= a) & (t <= b)
        e = np.linalg.norm(log.col("x", "y")[occ] - log.col("x_teo", "y_teo")[occ], axis=1) * 1000
        out["oclusion_cuadros"] = int(occ.sum())
        out["oclusion_err_max_mm"] = float(e.max()) if len(e) else np.nan
        after = (t > b)
        k = np.argmax(after)
        e2 = np.linalg.norm(log.col("x", "y")[k:k + 3] - log.col("x_teo", "y_teo")[k:k + 3], axis=1)
        out["tras_oclusion_err_mm"] = (e2 * 1000).tolist()
    return out


def data_table_rows(log, every=3, axes=(0, 1)):
    """Filas seleccionadas para las tablas comparativas de la memoria."""
    rows = []
    for i in range(0, len(log), every):
        s = log.samples[i]
        rows.append(dict(i=i, t=s.t, x_teo=s.x_teo, x_med=s.x_med, y_teo=s.y_teo, y_med=s.y_med,
                         z_teo=s.z_teo, z_med=s.z_med,
                         vx_teo=s.vx_teo, vx=s.vx, vy_teo=s.vy_teo, vy=s.vy,
                         ax_teo=s.ax_teo, ax=s.ax, ay_teo=s.ay_teo, ay=s.ay,
                         detectada=s.detectada))
    return rows


# ----------------------------------------------------------------------
# Figuras de trayectorias
# ----------------------------------------------------------------------
def fig_trajectories(results, out_fig):
    keys = ["T1", "T2", "T3", "T4", "T5", "T7"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, k in zip(axs.ravel(), keys):
        log, tj = results[k]
        teo_t = np.linspace(0, log.col("t")[-1], 300)
        eng = SimEngine(tj.wind, g=tj.g, r0=tj.r0, v0=tj.v0)
        r_teo, _, _ = eng.theoretical(teo_t)
        ax.plot(r_teo[:, 0], r_teo[:, 1], "--", color=C_TEO, lw=1.6, label="Teórica")
        det = np.array([s.detectada for s in log.samples])
        x, y = log.col("x_med"), log.col("y_med")
        ax.plot(x[det], y[det], "o", ms=4.2, color=C_MED, mec="white", mew=0.6,
                label="Medida (visión)")
        if not det.all():
            kx, ky = log.col("x"), log.col("y")
            ax.plot(kx[~det], ky[~det], "s", ms=4.6, mfc="none", mec=C_FD, mew=1.4,
                    label="Predicción (oculta)")
        ax.set_title(f"{k} · {tj.name}", fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 0.56)
        ax.set_aspect("equal")
    for ax in axs[1]:
        ax.set_xlabel("x (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("y (m)")
    h, l = [], []
    for ax in axs.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, l, loc="upper left", ncol=3, fontsize=9, bbox_to_anchor=(0.01, 0.955))
    fig.suptitle("Las trayectorias medidas siguen a las teóricas en los seis casos",
                 x=0.015, ha="left", y=0.995, fontsize=11, color=INK)
    fig.savefig(out_fig / "fig_trayectorias.png")
    plt.close(fig)


def fig_derivatives(log, tj, out_fig, name, comp=1, title="", a_ylim=None):
    """v y a de una componente: teoría vs Kalman, diferencias finitas y SG."""
    t = log.col("t")
    _, d = method_errors(log, tj.axes)
    lab = "xyz"[comp]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
    v_teo = log.col(f"v{lab}_teo")
    a_teo = log.col(f"a{lab}_teo")
    for ax, teo, kal, fd, sg, ylab in [
            (axs[0], v_teo, log.col(f"v{lab}"), d["fd_v"][:, comp], d["sg_v"][:, comp],
             f"v{lab} (m/s)"),
            (axs[1], a_teo, log.col(f"a{lab}"), d["fd_a"][:, comp], d["sg_a"][:, comp],
             f"a{lab} (m/s²)")]:
        ax.plot(t, teo, "--", color=C_TEO, lw=1.8, label="Teórica")
        ax.plot(t, fd, "-", color=C_FD, lw=1.4, marker="o", ms=3, label="Diferencias finitas")
        ax.plot(t, sg, "-", color=C_SG, lw=1.6, label="Savitzky–Golay (fuera de línea)")
        ax.plot(t, kal, "-", color=C_MED, lw=2.0, label="Kalman (tiempo real)")
        ax.set_xlabel("t (s)")
        ax.set_ylabel(ylab)
    if a_ylim:
        axs[1].set_ylim(*a_ylim)
    axs[0].legend(fontsize=8, loc="best")
    fig.suptitle(title, x=0.02, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out_fig / name)
    plt.close(fig)


def fig_3d(log, tj, out_fig):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(6.4, 4.6))
    ax = fig.add_subplot(111, projection="3d")
    t = np.linspace(0, log.col("t")[-1], 200)
    eng = SimEngine(tj.wind, g=tj.g, r0=tj.r0, v0=tj.v0)
    r, _, _ = eng.theoretical(t)
    ax.plot(r[:, 0], r[:, 2], r[:, 1], "--", color=C_TEO, lw=1.6, label="Teórica")
    ax.plot(log.col("x"), log.col("z"), log.col("y"), "-", color=C_MED, lw=2, label="Kalman")
    ax.scatter(log.col("x_med"), log.col("z_med"), log.col("y_med"), s=10, color=C_FD,
               label="Medición (tamaño aparente)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_zlabel("y (m)")
    ax.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax.view_init(elev=18, azim=-62)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("T6: la profundidad z por tamaño aparente es la componente más ruidosa",
                 fontsize=10, color=INK, loc="left")
    fig.savefig(out_fig / "fig_T6_3d.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Ajustes: filtro, ventana de búsqueda y rendimiento
# ----------------------------------------------------------------------
def exp_kalman_tuning(cam, cal, results_by_key):
    """Barrido de q (densidad del jerk) sin ruido extra y con 1 px de ruido."""
    rows = []
    for q in [2, 10, 20, 50, 200, 1500]:
        row = dict(q=q)
        for sigma in (0.0, 1.0):
            for key in ["T1", "T3"]:
                tj = [t for t in trajectories() if t.key == key][0]
                vs, as_ = [], []
                for seed in (1, 2, 3):
                    log, _, _, _ = run_trajectory(tj, cam, cal, KalmanParams(jerk_psd=q), seed=seed,
                                                  extra_px_noise=sigma)
                    m, _ = method_errors(log, tj.axes, skip=5)
                    vs.append(m["kalman"]["v"])
                    as_.append(m["kalman"]["a"])
                tag = f"{key}_s{int(sigma)}"
                row[f"{tag}_v"] = float(np.mean(vs))
                row[f"{tag}_a"] = float(np.mean(as_))
        rows.append(row)
    return rows


def exp_noise(cam, cal):
    """Sensibilidad al ruido: se suma ruido gaussiano al centro detectado para
    emular la fluctuación de una cámara real (compresión, parpadeo, sensor)."""
    rows = []
    for sigma in [0.0, 0.5, 1.0, 2.0]:
        row = dict(sigma_px=sigma)
        for key in ["T1", "T3"]:
            tj = [t for t in trajectories() if t.key == key][0]
            acc = {"r": [], "kalman": [], "dif_finitas": [], "savitzky_golay": []}
            for seed in (1, 2, 3):
                log, _, _, _ = run_trajectory(tj, cam, cal, seed=seed, extra_px_noise=sigma)
                m, _ = method_errors(log, tj.axes, skip=5)
                acc["r"].append(log.rmse("m", tj.axes, skip=5) * 1000)
                for k in ("kalman", "dif_finitas", "savitzky_golay"):
                    acc[k].append(m[k]["a"])
            row[f"{key}_r_mm"] = float(np.mean(acc["r"]))
            for k in ("kalman", "dif_finitas", "savitzky_golay"):
                row[f"{key}_a_{k}"] = float(np.mean(acc[k]))
        rows.append(row)
    return rows


def exp_performance(cam, cal):
    """ms por cuadro de la cadena de visión con y sin ventana / corrección completa."""
    tj = [t for t in trajectories() if t.key == "T1"][0]
    out = {}
    for name, kw in [("ventana_roi", dict(use_roi=True)),
                     ("cuadro_completo", dict(use_roi=False))]:
        log, _, _, _ = run_trajectory(tj, cam, cal, seed=4, **kw)
        ms = log.col("ms")[1:]
        out[name] = dict(medio=float(ms.mean()), p95=float(np.percentile(ms, 95)))
    # corrección del cuadro completo (paso 2 del diseño) frente a corregir solo el punto
    img = cam.render_scene(np.array([[0.5, 0.3, 0.02]]))
    t0 = time.perf_counter()
    for _ in range(30):
        cal.undistort(img)
    out["undistort_cuadro_ms"] = (time.perf_counter() - t0) / 30 * 1000
    t0 = time.perf_counter()
    for _ in range(300):
        cal.undistort_points([[600, 300]])
    out["undistort_punto_ms"] = (time.perf_counter() - t0) / 300 * 1000
    t0 = time.perf_counter()
    for _ in range(20):
        cam.render_scene(np.array([[0.5, 0.3, 0.02]] * 5))
    out["render_sintetico_ms"] = (time.perf_counter() - t0) / 20 * 1000
    return out


def exp_fields():
    r = np.array([0.7, 0.4, 0.05])
    rows = []
    for f in [ConstantField(0.01, 0, 0.003), VortexField(0.03), SourceField(-0.02), ShearField(0.05),
              GravityField()]:
        dn, cn = numeric_div_curl(f, r)
        rows.append(dict(campo=f.name, div_analitica=f.divergence(r), div_numerica=float(dn),
                         rot_analitico=f.curl(r).tolist(), rot_numerico=cn.tolist(),
                         dif_max=float(max(abs(f.divergence(r) - dn),
                                           np.abs(f.curl(r) - cn).max()))))
    return rows


def exp_integrators():
    """Verlet frente a Euler explícito contra la solución analítica (2 s, solo gravedad)."""
    g = config.G_STANDARD
    dt = config.SIM_DT
    n = int(round(2.0 / dt))
    r_e = np.zeros(2)
    v_e = np.array([1.0, 5.0])
    r_v, v_v = r_e.copy(), v_e.copy()
    a = np.array([0.0, -g])
    for _ in range(n):
        r_e, v_e = r_e + v_e * dt, v_e + a * dt
        r_v = r_v + v_v * dt + 0.5 * a * dt * dt
        v_v = v_v + a * dt
    T = n * dt
    exact = np.array([1.0, 5.0]) * T + 0.5 * a * T * T
    return dict(t=T, err_euler_mm=float(np.linalg.norm(r_e - exact) * 1000),
                err_verlet_mm=float(np.linalg.norm(r_v - exact) * 1000),
                prediccion_euler_mm=float(0.5 * g * dt * T * 1000))


# ----------------------------------------------------------------------
def run_all(out_dir="resultados"):
    out = Path(out_dir)
    (out / "datos").mkdir(parents=True, exist_ok=True)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figuras"
    t_start = time.time()
    cam = VirtualCamera()
    summary = {"camara_virtual": dict(K=cam.K.tolist(), dist=cam.dist.tolist(),
                                      distancia_m=config.CAMERA_DISTANCE)}

    print("1/6 Calibración intrínseca y del plano ...")
    cal, variants, chosen = exp_calibration(cam, fig_dir)
    cal.save(out / "calibration_simulacion.json")
    summary["calibracion_variantes"] = variants
    summary["calibracion"] = chosen

    print("2/6 Prueba estática en rejilla ...")
    summary["rejilla"] = exp_static_grid(cam, cal, fig_dir)

    print("3/6 Trayectorias ...")
    results, traj_summary, tables = {}, [], {}
    for tj in trajectories():
        log, eng, frames, vdev = run_trajectory(
            tj, cam, cal, save_frames_at={8, 14} if tj.key == "T1" else None)
        log.to_csv(out / "datos" / f"{tj.key}.csv")
        results[tj.key] = (log, tj)
        traj_summary.append(summarize(tj, log, vdev))
        tables[tj.key] = data_table_rows(log, every=2 if len(log) < 30 else 4, axes=tj.axes)
        for n, img in frames.items():
            cv2.imwrite(str(fig_dir / f"fig_panelA_{tj.key}_{n}.png"), img)
    summary["trayectorias"] = traj_summary
    summary["tablas"] = tables
    fig_trajectories(results, fig_dir)
    tj1 = results["T1"][1]
    log_n, _, _, _ = run_trajectory(tj1, cam, cal, seed=2, extra_px_noise=1.0)
    log_n.to_csv(out / "datos" / "T1_ruido_1px.csv")
    fig_derivatives(log_n, tj1, fig_dir, "fig_T1_derivadas.png", comp=1, a_ylim=(-30, 10),
                    title="T1 con 1 px de ruido: derivar la posición amplifica el ruido; "
                          "el filtro lo contiene")
    fig_derivatives(*results["T3"], fig_dir, "fig_T3_derivadas.png", comp=0,
                    title="T3: con aceleración variable el filtro en tiempo real se retrasa; "
                          "Savitzky–Golay sigue a la teoría")
    fig_3d(*results["T6"], fig_dir)

    print("4/6 Ajuste del filtro de Kalman ...")
    summary["kalman_q"] = exp_kalman_tuning(cam, cal, results)

    print("4b/6 Sensibilidad al ruido ...")
    summary["ruido"] = exp_noise(cam, cal)

    print("5/6 Rendimiento ...")
    summary["rendimiento"] = exp_performance(cam, cal)

    print("6/6 Campos e integradores ...")
    summary["campos"] = exp_fields()
    summary["integradores"] = exp_integrators()
    summary["duracion_total_s"] = time.time() - t_start

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    (out / "resumen.json").write_text(json.dumps(_clean(summary), indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"Listo en {summary['duracion_total_s']:.0f} s -> {out.resolve()}")
    return summary


if __name__ == "__main__":
    run_all()
