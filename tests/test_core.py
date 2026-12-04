"""Pruebas unitarias de VectorFieldSim 3D:  python -m pytest -q"""
import numpy as np
import pytest

from vectorfieldsim import config
from vectorfieldsim.fields import (ConstantField, VortexField, SourceField, ShearField,
                                   GravityField, numeric_div_curl)
from vectorfieldsim.sim_engine import SimEngine
from vectorfieldsim.kinematics import Kinematics, finite_differences, local_poly_derivatives
from vectorfieldsim.virtual_camera import VirtualCamera
from vectorfieldsim.calibration import Calibration
from vectorfieldsim.vision import ColorTracker
from vectorfieldsim.logger import DataLogger, Sample


@pytest.mark.parametrize("field", [ConstantField(0.01, 0, 0.002), VortexField(0.03),
                                   SourceField(-0.02), ShearField(0.05), GravityField()])
def test_div_curl_analitico_igual_a_numerico(field):
    r = np.array([0.3, 0.2, 0.05])
    div, curl = numeric_div_curl(field, r)
    assert div == pytest.approx(field.divergence(r), abs=1e-8)
    assert curl == pytest.approx(field.curl(r), abs=1e-8)


def test_verlet_exacto_con_aceleracion_constante():
    eng = SimEngine(ConstantField(0.006, 0, 0), r0=(0.1, 0.1, 0.02), v0=(0.5, 2.0, 0))
    traj = eng.run(0.5)
    t = np.array([s.t for s in traj])
    r = np.array([s.r for s in traj])
    r_teo, _, _ = eng.theoretical(t)
    assert np.abs(r - r_teo).max() < 1e-12


def test_state_at_coincide_con_la_teoria():
    eng = SimEngine(VortexField(0.03) + SourceField(-0.06), g=1.62, r0=(0.65, 0.2, 0.02),
                    v0=(0, 0.7, 0))
    for t in [0.013, 0.25, 0.4, 0.77]:      # antes de que salga del dominio
        s = eng.state_at(t)
        r_teo, _, _ = eng.theoretical([t])
        assert np.linalg.norm(s.r - r_teo[0]) < 5e-4


def test_kalman_recupera_la_gravedad():
    rng = np.random.default_rng(0)
    kin = Kinematics()
    t = np.arange(0, 0.6, 1 / 30)
    r = np.column_stack([0.1 + 1.2 * t, 0.06 + 3.0 * t - 0.5 * 9.81 * t ** 2, np.full_like(t, 0.02)])
    for ti, ri in zip(t, r + rng.normal(0, 0.0005, r.shape)):
        out = kin.update(ti, ri)
    _, v, a = out
    assert a[1] == pytest.approx(-9.81, abs=0.8)
    assert v[1] == pytest.approx(3.0 - 9.81 * t[-1], abs=0.05)


def test_derivadas_numericas_en_parabola_exacta():
    t = np.sort(np.random.default_rng(1).uniform(0, 0.5, 20))
    r = np.column_stack([2 * t, -4.9 * t ** 2, 0 * t])
    _, a = finite_differences(t, r)
    _, v_sg, a_sg = local_poly_derivatives(t, r)
    assert np.nanmax(np.abs(a[:, 1] + 9.8)) < 1e-6
    assert np.nanmax(np.abs(a_sg[:, 1] + 9.8)) < 1e-6
    assert np.nanmax(np.abs(v_sg[:, 1] + 9.8 * t)) < 1e-6


@pytest.fixture(scope="module")
def cam_cal():
    cam = VirtualCamera()
    cal = Calibration(cam.K, cam.dist)
    cal.calibrate_plane(cam.render_scene(None))
    return cam, cal


def test_plano_y_pelota_en_reposo(cam_cal):
    cam, cal = cam_cal
    assert cal.plane_report.ids_found == [0, 1, 2, 3]
    assert cal.plane_report.accepted
    P = np.array([0.42, 0.31, config.BALL_DIAMETER / 2])
    det = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR)).detect(cam.render_scene(P[None]))
    r = cal.px_to_world(det.u, det.v, mode="plano")
    assert np.linalg.norm(r[:2] - P[:2]) < 0.001          # menos de 1 mm


def test_k_absurda_se_rechaza():
    from vectorfieldsim.calibration import check_intrinsics
    K_mala = np.array([[18752.6, 0, 962.7], [0, 16750.4, 1332.2], [0, 0, 1]])   # caso real del 23 nov
    assert len(check_intrinsics(K_mala, np.array([-12.9, 536.0, 0, 0, 0]), (1280, 720))) >= 3
    K_buena = np.array([[1065.0, 0, 636.5], [0, 1063.0, 361.8], [0, 0, 1]])
    assert check_intrinsics(K_buena, np.array([-0.12, 0.06, 0, 0, 0]), (1280, 720)) == []


def test_tiempos_reales_de_video(tmp_path):
    import cv2
    from vectorfieldsim.sources import FileSource
    path = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(3):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    (tmp_path / "v_tiempos.csv").write_text("cuadro,t\n0,0.0\n1,0.1\n2,0.2\n", encoding="utf-8")
    src = FileSource(path)
    ts = [src.read()[1] for _ in range(3)]
    assert ts == pytest.approx([0.0, 0.1, 0.2])


def test_deteccion_en_2k(cam_cal):
    """Con el doble de resolución la pelota tiene 4 veces el área y debe seguir detectándose."""
    import cv2
    cam, _ = cam_cal
    img = cam.render_scene(np.array([[0.4, 0.3, 0.02]]))
    big = cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_CUBIC)
    tr = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR))
    d1, d2 = tr.detect(img), tr.detect(big)
    assert d1 is not None and d2 is not None
    assert d2.u == pytest.approx(2 * d1.u + 0.5, abs=1.0)


def test_resolucion_distinta_a_la_calibrada(cam_cal):
    cam, _ = cam_cal
    cal = Calibration(cam.K, cam.dist)
    cal.size = (1280, 720)
    with pytest.raises(RuntimeError, match="--resolucion 1280x720"):
        cal.check_frame_size(np.zeros((1440, 2560, 3), np.uint8))


def test_formato_resolucion():
    from vectorfieldsim.main import parse_res
    assert parse_res("2560x1440") == (2560, 1440)
    assert parse_res("1920×1080") == (1920, 1080)


class _CapFalsa:
    """Cámara simulada: se aclara durante 0.3 s, como una cámara web al encender."""
    def __init__(self, cambia_brillo_al_fijar=False, tinte_azul_al_fijar=False):
        import time
        self.t0 = time.monotonic()
        self.props = {}
        self.salto = cambia_brillo_al_fijar
        self.azul = tinte_azul_al_fijar
        self.fijada = False

    def read(self):
        import time
        dt = time.monotonic() - self.t0
        nivel = min(120.0, 20 + 400 * dt)
        img = np.full((48, 64, 3), nivel, np.float32)
        if self.fijada and self.salto:
            img[:] = 30.0
        if self.fijada and self.azul:                 # mismo brillo, color frío
            img[..., 0] *= 1.35
            img[..., 2] *= 0.65
        time.sleep(0.005)
        return True, np.clip(img, 0, 255).astype(np.uint8)

    def get(self, prop):
        return self.props.get(prop, -5.0)

    def set(self, prop, val):
        import cv2
        self.props[prop] = val
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE and val in (0, 0.25):
            self.fijada = True
        return True

    def release(self):
        pass


def _camara_falsa(**kw):
    from vectorfieldsim.sources import CameraSource
    cam = CameraSource.__new__(CameraSource)
    cam.cap = _CapFalsa(**kw)
    cam.t0 = 0.0
    return cam


def test_ajuste_inicial_descarta_cuadros_oscuros():
    cam = _camara_falsa()
    ref = cam.warmup(0.4)
    assert ref == pytest.approx([120, 120, 120], abs=1)   # ya terminó de aclararse
    frame, t, _ = cam.read()
    assert frame.mean() == pytest.approx(120, abs=1) and t < 0.1   # el tiempo empieza tras el ajuste
    assert "se mantuvieron" in cam.lock_settings(ref)


def test_bloqueo_rechazado_vuelve_a_automatico():
    cam = _camara_falsa(cambia_brillo_al_fijar=True)
    ref = cam.warmup(0.4)
    assert "automático" in cam.lock_settings(ref)


def test_tinte_azul_se_detecta_y_se_revierte():
    import cv2
    cam = _camara_falsa(tinte_azul_al_fijar=True)
    ref = cam.warmup(0.4)
    assert "automático" in cam.lock_settings(ref)
    assert cam.cap.props[cv2.CAP_PROP_AUTO_WB] == 1


def test_lector_espera_el_ajuste():
    from vectorfieldsim.app_controller import LatestFrameReader
    rd = LatestFrameReader(_camara_falsa(), warmup_s=0.3)
    frame, t, _ = rd.read()
    assert frame is not None and frame.mean() > 100
    rd.release()


def test_csv_ida_y_vuelta(tmp_path):
    log = DataLogger()
    log.append(Sample(t=0.0, x=0.1, y=0.2, detectada=True, fuente="simulacion"))
    log.append(Sample(t=0.033))
    path = log.to_csv(tmp_path / "datos.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("t,u,v,d,x,y,z")
    assert len(lines) == 3


# ---------------------------------------------------------------- asistente
@pytest.fixture(scope="module")
def sesion_calibrada():
    from vectorfieldsim.calib_session import CalibrationSession
    from vectorfieldsim.app_controller import random_board_poses
    cam = VirtualCamera(plane_size=(0.31, 0.25))
    s = CalibrationSession()
    for rv, tv in random_board_poses(cam, 22, 5):
        img = cam.render_chessboard(rv, tv)
        s.lens_step(img)
        s.lens_step(img)                       # segundo cuadro igual = tablero quieto
    return cam, s


def test_asistente_exige_variedad_de_vistas(sesion_calibrada):
    from vectorfieldsim.calib_session import CalibrationSession
    cam, s = sesion_calibrada
    assert s.lens_ready()
    rep = s.compute_lens()
    assert rep.accepted and rep.K[0, 0] == pytest.approx(1065, rel=0.01)
    # el caso del 23 nov: el mismo tablero fijo, visto muchas veces, no cuenta como vistas nuevas
    s2 = CalibrationSession()
    from vectorfieldsim.app_controller import random_board_poses
    rv, tv = random_board_poses(cam, 1, 9)[0]
    img = cam.render_chessboard(rv, tv)
    for _ in range(20):
        s2.lens_step(img)
    assert len(s2.views) == 1 and not s2.lens_ready()


def test_asistente_plano_con_medidas_reales(sesion_calibrada):
    cam, s = sesion_calibrada
    s.compute_lens()
    s.set_plane(0.31, 0.25)
    rep = s.calibrate_plane(cam.render_scene(None))
    assert rep.accepted
    s.set_plane(1.00, 0.56)                    # medidas equivocadas: debe rechazarse
    assert not s.calibrate_plane(cam.render_scene(None)).accepted
    s.set_plane(0.31, 0.25)
    s.calibrate_plane(cam.render_scene(None))


def test_asistente_color_con_un_clic(sesion_calibrada):
    cam, s = sesion_calibrada
    P = np.array([0.15, 0.12, 0.02])
    img = cam.render_scene(P[None])
    u, v = cam.project(P[None])[0]
    s.pick_color(img, u, v)
    _, info = s.color_step(img)
    assert info["detectado"] and info["fondo_pct"] < 5
    r = s.cal.px_to_world(s.last_detection.u, s.last_detection.v)
    assert np.linalg.norm(r[:2] - P[:2]) < 0.001


def test_color_rojo_que_cruza_cero():
    import cv2
    from vectorfieldsim.calib_session import CalibrationSession
    img = np.full((720, 1280, 3), 40, np.uint8)
    cv2.circle(img, (400, 300), 30, (30, 20, 200), -1)
    cv2.circle(img, (400, 300), 15, (60, 10, 210), -1)
    s = CalibrationSession()
    lo, hi = s.pick_color(img, 400, 300, radius=25)
    assert lo[0] > hi[0]                       # el rango da la vuelta por 0/180
    assert s.tracker.detect(img) is not None


def test_plano_rechaza_lente_invalida(cam_cal):
    cam, _ = cam_cal
    cal = Calibration([[18752.6, 0, 962.7], [0, 16750.4, 1332.2], [0, 0, 1]],
                      [-12.9, 536.0, 0, 0, 0])            # la lente guardada el 23 nov
    with pytest.raises(RuntimeError, match="no es válida"):
        cal.calibrate_plane(cam.render_scene(None))


def test_camara_lenta_no_cuenta_como_quieto():
    """Con pocos fps la ventana ve el mismo cuadro varias veces: no debe capturar por eso."""
    from vectorfieldsim.calib_session import CalibrationSession
    from vectorfieldsim.app_controller import random_board_poses
    cam = VirtualCamera()
    rv, tv = random_board_poses(cam, 1, 2)[0]
    img = cam.render_chessboard(rv, tv)
    s = CalibrationSession()
    for _ in range(6):
        s.lens_step(img, frame_id=1)           # el mismo cuadro repetido
    assert len(s.views) == 0
    s.lens_step(img.copy(), frame_id=2)        # un cuadro nuevo igual: ahora sí está quieto
    assert len(s.views) == 1


def test_tablero_borroso_no_se_captura():
    import cv2
    from vectorfieldsim.calib_session import CalibrationSession
    from vectorfieldsim.app_controller import random_board_poses
    cam = VirtualCamera()
    rv, tv = random_board_poses(cam, 1, 3)[0]
    img = cv2.GaussianBlur(cam.render_chessboard(rv, tv), (0, 0), 6)
    s = CalibrationSession()
    _, msg = s.lens_step(img)
    s.lens_step(img)
    assert len(s.views) == 0 or "borrosa" in msg


def test_vistas_malas_se_descartan(sesion_calibrada):
    from vectorfieldsim.calib_session import CalibrationSession
    _, base = sesion_calibrada
    s = CalibrationSession()
    s.size = base.size
    s.views = list(base.views)
    rng = np.random.default_rng(0)
    for k in (1, 6, 11):                       # tres vistas con el tablero "doblado"
        v = s.views[k]
        bad = v.corners + rng.normal(0, 6, v.corners.shape).astype(np.float32)
        s.views[k] = type(v)(bad, v.center, v.scale, v.yaw, v.pitch, v.cell, v.tilt)
    rep = s.compute_lens()
    assert s.removed_views >= 3 and rep.accepted


def test_lente_gran_angular_usa_k3():
    """Cámara de laptop con mucha distorsión: el modelo con k3 libre debe elegirse solo."""
    from vectorfieldsim.calib_session import CalibrationSession
    from vectorfieldsim.app_controller import random_board_poses
    K = np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]])        # unos 90° de campo
    dist = np.array([-0.32, 0.12, 0.0, 0.0, -0.02])
    cam = VirtualCamera(K=K, dist=dist)
    s = CalibrationSession()
    for rv, tv in random_board_poses(cam, 22, 4):
        img = cam.render_chessboard(rv, tv)
        s.lens_step(img)
        s.lens_step(img)
    rep = s.compute_lens()
    assert rep.accepted and rep.K[0, 0] == pytest.approx(640, rel=0.03)


def test_fps_y_codec_de_camara_falsa():
    from vectorfieldsim.sources import _measure_fps, _fourcc_text
    cap = _CapFalsa()
    assert _measure_fps(cap, n=5) > 50          # la falsa tarda 5 ms por cuadro
    assert isinstance(_fourcc_text(cap), str)


def test_calibracion_guarda_sistema_de_captura(tmp_path):
    from vectorfieldsim.calibration import Calibration
    c = Calibration(np.diag([1500.0, 1500.0, 1.0]), np.zeros(5))
    c.camera_index, c.camera_resolution, c.camera_backend = 0, (1920, 1080), "msmf"
    p = tmp_path / "cal.json"
    c.save(p)
    c2 = Calibration.load(p)
    assert c2.camera_backend == "msmf" and c2.camera_resolution == (1920, 1080)


def test_detecta_tablero_doblado():
    import cv2
    from vectorfieldsim.calib_session import board_flatness_px
    from vectorfieldsim.virtual_camera import chessboard_object_points
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    o = chessboard_object_points().reshape(-1, 3)
    o = o - o.mean(axis=0)
    rv, tv = np.array([0.3, -0.4, 0.05]), np.array([0.0, 0.0, 0.6])
    flat, _ = cv2.projectPoints(o, rv, tv, K, None)
    bent = o + np.c_[np.zeros((len(o), 2)), 0.008 * (o[:, 0] / 0.1) ** 2]
    curv, _ = cv2.projectPoints(bent, rv, tv, K, None)
    sq = 1500 * 0.025 / 0.6
    assert board_flatness_px(flat) < 0.1
    assert board_flatness_px(curv) > max(1.0, 0.03 * sq)


def _marcadores_sinteticos(cal, world):
    import cv2
    from vectorfieldsim import config
    K = cal.K
    rv = np.array([np.pi + 0.2, -0.1, 0.02])
    R = cv2.Rodrigues(rv)[0]
    tv = -R @ np.array([cal.plane_w / 2, cal.plane_h / 2, 0]) + np.array([0, 0, 1.4])
    return {i: cv2.projectPoints(world[i], rv, tv, K, cal.dist)[0].reshape(4, 2).astype(np.float32)
            for i in config.MARKER_IDS}


def test_camara_mide_distancias_y_marcador_girado():
    from vectorfieldsim.calibration import Calibration
    cal = Calibration(np.array([[1600.0, 0, 960], [0, 1600.0, 540], [0, 0, 1]]), np.zeros(5))
    cal.plane_w, cal.plane_h = 0.957, 0.548
    world = cal.marker_world_corners()
    found = _marcadores_sinteticos(cal, world)
    cal.detect_markers = lambda f: found
    m = cal.measure_markers(None)
    assert abs(m["ancho"] - 0.957) < 0.005 and abs(m["alto"] - 0.548) < 0.005
    assert m["avisos"] == []
    c = world[2].mean(axis=0)                     # M3 girado 90°
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    world[2] = (world[2] - c) @ R.T + c
    found2 = _marcadores_sinteticos(cal, world)
    cal.detect_markers = lambda f: found2
    assert any("M3 está girado" in a for a in cal.measure_markers(None)["avisos"])


def test_plano_tolera_marcadores_un_poco_chuecos():
    from vectorfieldsim.calibration import Calibration
    cal = Calibration(np.array([[1600.0, 0, 960], [0, 1600.0, 540], [0, 0, 1]]), np.zeros(5))
    cal.plane_w, cal.plane_h = 0.762, 0.416
    cal.size = (1920, 1080)
    world = cal.marker_world_corners()
    for i, deg in zip(world, (-2.7, -1.2, -2.2, -3.0)):   # como los pegó el usuario
        a = np.radians(deg)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        c = world[i].mean(axis=0)
        world[i] = (world[i] - c) @ R.T + c
    found = _marcadores_sinteticos(cal, world)
    cal.detect_markers = lambda f: found
    rep = cal.calibrate_plane(np.zeros((1080, 1920, 3), np.uint8))
    assert rep.accepted and rep.max_mm < 0.2
    assert abs(rep.marker_rot_deg[3] + 3.0) < 0.3


def test_tiempos_con_temblor_se_regularizan():
    from vectorfieldsim.sources import regularize_times
    true = np.arange(120) / 30.0
    jitter = np.zeros(120)
    for i in range(10, 120, 11):          # patrón real: 32, 32, …, 48 ms
        jitter[i - 10:i] = -np.arange(1, 11) * 0.0015
    read = true + jitter
    r = np.array(regularize_times(read))
    assert np.abs(np.diff(r) - 1 / 30).max() < 0.002
    drop = np.delete(true, [50, 51])       # dos cuadros perdidos se conservan
    r2 = np.diff(regularize_times(drop))
    assert abs(r2.max() - 3 / 30) < 0.003


def test_objeto_oscuro_se_segmenta_por_brillo():
    import cv2
    from vectorfieldsim.calib_session import CalibrationSession
    img = np.full((360, 640, 3), (175, 180, 170), np.uint8)
    cv2.circle(img, (320, 180), 18, (36, 31, 30), -1)
    s = CalibrationSession()
    low, high = s.pick_color(img, 320, 180)
    assert low == (0, 0, 0) and high[0] == 179 and 60 <= high[2] <= 110
    det = s.tracker.detect(img)
    assert det is not None and abs(det.u - 320) < 1.5


def test_prueba_estatica_en_simulacion(cam_cal, tmp_path):
    from vectorfieldsim import static_test as st
    cam, cal = cam_cal
    pts = st.default_points(cal.plane_w, cal.plane_h)
    assert len(pts) == 9 and pts[0] == (round(cal.plane_w * 0.2, 2), round(cal.plane_h * 0.2, 2))
    tr = ColorTracker(config.TrackerParams.for_color(config.SIM_BALL_COLOR))
    res = []
    for x, y in pts:
        f = cam.render_scene(np.array([[x, y, config.BALL_DIAMETER / 2]]))
        res.append(st.measure_point(cal, tr, [f, f], (x, y)))
    s = st.summarize(res)
    assert s["cumple"] and s["rmse_mm"] < 1.0
    p = st.save_csv(tmp_path / "e.csv", res)
    assert len(p.read_text(encoding="utf-8").strip().splitlines()) == 10
    assert st.parse_points("0.15,0.10; 0.38,0.21") == [(0.15, 0.10), (0.38, 0.21)]


# ----------------------------------------------------------------------
# Reinicio de video y simulación (corrección de diciembre de 2026)
# ----------------------------------------------------------------------
def _wait(cond, t_max=8.0):
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < t_max:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _drain(ctl):
    import queue
    items = []
    try:
        while True:
            items.append(ctl.out_q.get_nowait())
    except queue.Empty:
        pass
    return items


@pytest.fixture
def video_path(cam_cal, tmp_path):
    import cv2
    cam, _ = cam_cal
    p = tmp_path / "corto.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (cam.W, cam.H))
    for k in range(12):
        w.write(cam.render_scene(np.array([[0.2 + 0.03 * k, 0.3, 0.02]])))
    w.release()
    return p


def test_reiniciar_video_vuelve_al_primer_cuadro(cam_cal, video_path):
    from vectorfieldsim.app_controller import AppController
    ctl = AppController("no_existe.json")
    ctl.cal = cam_cal[1]
    ctl.open_source("archivo", path=str(video_path))
    ctl.start()
    assert _wait(lambda: ctl.finished)                 # el video llegó al final
    assert len(ctl.logger) == 12
    t0 = ctl.logger.samples[0].t
    ctl.reset()                                         # antes: FileSource(None) y no arrancaba
    assert _wait(lambda: ctl.finished)
    assert len(ctl.logger) == 12 and ctl.logger.samples[0].t == pytest.approx(t0)
    _drain(ctl)
    ctl.start()                                         # Iniciar tras el fin también reabre
    assert _wait(lambda: ctl.finished) and len(ctl.logger) == 12
    ctl.stop(); ctl.close_source()


def test_reiniciar_simulacion_vuelve_a_r0(cam_cal):
    from vectorfieldsim.app_controller import AppController
    ctl = AppController("no_existe.json")
    ctl.calibrate_simulation(n_views=10)
    ctl.open_source("simulacion")
    ctl.start()
    assert _wait(lambda: len(ctl.logger) > 15)
    t_antes = ctl.logger.samples[-1].t
    ctl.reset()
    assert ctl.running and ctl.thread.is_alive()       # antes quedaba detenida
    assert _wait(lambda: len(ctl.logger) > 3)
    assert ctl.logger.samples[0].t < t_antes and ctl.logger.samples[0].t < 0.1
    ctl.stop(); ctl.close_source()
    assert not ctl.running
