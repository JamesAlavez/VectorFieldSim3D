"""Línea de comandos de VectorFieldSim 3D.

    python -m vectorfieldsim                      abre la interfaz gráfica
    python -m vectorfieldsim calibrar             asistente de calibración (lente, plano y color)
    python -m vectorfieldsim camaras              lista las cámaras, sus resoluciones y fps
    (los comandos con cámara aceptan --camara N y --resolucion ANCHOxALTO)
    python -m vectorfieldsim patrones             PDF imprimible: tablero y marcadores
    python -m vectorfieldsim calibrar-camara      parte A con la cámara (tablero)
    python -m vectorfieldsim calibrar-plano       parte B con la cámara (marcadores)
    python -m vectorfieldsim calibrar-tamano      corrección del diámetro (modo 3d)
    python -m vectorfieldsim grabar               graba un video para el modo archivo
    python -m vectorfieldsim rastrear             seguimiento sin GUI, guarda CSV
    python -m vectorfieldsim experimentos         pruebas del Entregable 4 (simulación)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import cv2

from . import config


def parse_res(text):
    """'2560x1440' -> (2560, 1440)."""
    try:
        w, h = text.lower().replace("×", "x").split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("usa el formato ANCHOxALTO, por ejemplo 2560x1440")


def _open_camera(index, resolution=None, warmup_s=None, cal=None):
    """Abre la cámara. Si no se dio --resolucion ni --sistema, usa los que quedaron
    guardados en la calibración (deben ser los mismos con los que se calibró)."""
    from .sources import CameraSource
    if index is None:
        index = cal.camera_index if cal is not None and cal.camera_index is not None else 0
    want = resolution or (tuple(cal.camera_resolution) if cal is not None and cal.camera_resolution
                          else config.CAMERA_RESOLUTION)
    backend = None
    if config.CAMERA_BACKEND == "auto" and cal is not None:
        backend = getattr(cal, "camera_backend", None)
    cam = CameraSource(index, resolution=want, backend=backend)
    secs = config.CAMERA_WARMUP_S if warmup_s is None else warmup_s
    if secs > 0:
        print(f"Ajustando la cámara a la luz ({secs:g} s)...")

        def show(frame, left):
            vis = _preview(frame).copy()
            cv2.putText(vis, f"Ajustando la camara... {max(left, 0):.0f} s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.imshow("VectorFieldSim 3D - ajuste de la camara", vis)
            cv2.waitKey(1)
        ref = cam.warmup(secs, show)
        cv2.destroyWindow("VectorFieldSim 3D - ajuste de la camara")
        if config.CAMERA_LOCK_SETTINGS:
            print("  " + cam.lock_settings(ref))
    frame, _, _ = cam.read()                       # el tamaño real es el del cuadro
    h, w = frame.shape[:2] if frame is not None else (0, 0)
    print(f"Cámara {index}: {w} × {h} (pedida {want[0]} × {want[1]}), códec {cam.codec()}")
    if (w, h) != tuple(want):
        print("Aviso: la cámara no admite la resolución pedida; usa la que entrega. "
              "Revisa las que admite con: python -m vectorfieldsim camaras")
    if w < config.FRAME_W or h < config.FRAME_H:
        print("Aviso: menos de 1280 × 720 (especificación 2 del proyecto)")
    return cam


def _preview(img, max_w=1280):
    """Reduce la imagen solo para mostrarla; el procesamiento usa la original."""
    if img.shape[1] <= max_w:
        return img
    f = max_w / img.shape[1]
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def cmd_calibrar_camara(a):
    """Captura vistas del tablero con la barra espaciadora y calcula K y dist."""
    from .calibration import Calibration
    cam = _open_camera(a.camara, a.resolucion, a.ajuste)
    imgs = []
    print("ESPACIO = capturar vista · C = calcular · ESC = salir.\n"
          "Sostén el tablero en la mano (no pegado en la pared) y en cada vista cámbialo de\n"
          "lugar y de inclinación: inclinado hacia adelante, hacia atrás y a los lados, cerca\n"
          "de las cuatro esquinas de la imagen. Mínimo 15 vistas distintas.")
    while True:
        frame, _, _ = cam.read()
        if frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = min(1.0, 1280 / gray.shape[1])          # vista previa rápida aun en 2K
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
        ok, corners = cv2.findChessboardCorners(small, config.CHESS_INNER,
                                                cv2.CALIB_CB_FAST_CHECK)
        vis = frame.copy()
        if ok:
            cv2.drawChessboardCorners(vis, config.CHESS_INNER, corners / f, ok)
        cv2.putText(vis, f"vistas: {len(imgs)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if ok else (0, 0, 255), 2)
        cv2.imshow("Calibracion de la camara", _preview(vis))
        key = cv2.waitKey(1) & 0xFF
        if key == 32 and ok:
            imgs.append(frame.copy())
        elif key in (ord("c"), ord("C")) and len(imgs) >= 3:
            break
        elif key == 27:
            cam.release()
            cv2.destroyAllWindows()
            return
    cam.release()
    cv2.destroyAllWindows()
    cal = Calibration()
    rep = cal.calibrate_camera(imgs)
    print(f"RMS de reproyección: {rep.rms_px:.3f} px ({rep.n_used}/{rep.n_images} vistas)")
    print("K =\n", np.round(rep.K, 2), "\ndist =", np.round(rep.dist, 4))
    if rep.accepted:
        cal.save(a.salida)
        print(f"ACEPTADA. Guardado en {a.salida}")
    else:
        print("REPETIR. No se guardó la calibración porque:")
        for prob in rep.problems:
            print("  -", prob)
        print("Casi siempre se debe a vistas con la misma inclinación: mueve e inclina el tablero.")


def cmd_calibrar_plano(a):
    from .calibration import Calibration
    cal = Calibration.load(a.calibracion)
    cam = _open_camera(a.camara, a.resolucion, a.ajuste, cal)
    print("Coloca los 4 marcadores en las esquinas del plano. ESPACIO = calibrar · ESC = salir")
    while True:
        frame, _, _ = cam.read()
        if frame is None:
            break
        found = cal.detect_markers(frame)
        vis = frame.copy()
        for mid, c in found.items():
            cv2.polylines(vis, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
            cv2.putText(vis, f"M{mid + 1}", tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
        cv2.imshow("Calibracion del plano", _preview(vis))
        key = cv2.waitKey(1) & 0xFF
        if key == 32 and len(found) == 4:
            rep = cal.calibrate_plane(frame)
            cal.save(a.calibracion)
            print(f"Plano: RMS {rep.rms_mm:.2f} mm, máximo {rep.max_mm:.2f} mm, "
                  f"{rep.scale_mm_per_px:.3f} mm/px -> "
                  f"{'ACEPTADO' if rep.accepted else 'REPETIR (criterio < 2 mm)'}")
            break
        if key == 27:
            break
    cam.release()
    cv2.destroyAllWindows()


def cmd_calibrar_tamano(a):
    """Pelota apoyada en el centro del plano: corrige el diámetro aparente."""
    from .calibration import Calibration
    from .vision import ColorTracker, ideal_diameter
    cal = Calibration.load(a.calibracion)
    cam = _open_camera(a.camara, a.resolucion, a.ajuste, cal)
    tr = ColorTracker()
    P = np.array([cal.plane_w / 2, cal.plane_h / 2, cal.ball_diameter / 2])
    meas = []
    print("Apoya la pelota en el centro del plano (0.50, 0.28) m. Se toman 30 cuadros.")
    while len(meas) < 30:
        frame, _, _ = cam.read()
        if frame is None:
            break
        d = tr.detect(frame)
        if d is not None:
            meas.append((P, ideal_diameter(cal, d)))
    cam.release()
    off, std = cal.calibrate_diameter(meas)
    cal.save(a.calibracion)
    print(f"Corrección del diámetro: {off:+.2f} px (σ = {std:.2f} px)")


def cmd_grabar(a):
    """Graba el video y, junto a él, el tiempo real de cada cuadro (<video>_tiempos.csv).

    El archivo de video siempre dice 30 fps, pero con poca luz las cámaras web
    entregan menos cuadros por segundo; sin los tiempos reales, las velocidades y
    aceleraciones saldrían mal escaladas.
    """
    cal = None
    path = getattr(a, "calibracion", "calibration.json")
    if os.path.exists(path):                     # grabar con la cámara con la que se calibró
        from .calibration import Calibration
        try:
            cal = Calibration.load(path)
        except (KeyError, ValueError):
            cal = None
    cam = _open_camera(a.camara, a.resolucion, a.ajuste, cal)
    out = None
    times = []
    t0 = time.monotonic()
    print(f"Grabando {a.segundos} s en {a.salida} ... (ESC para terminar antes)")
    while time.monotonic() - t0 < a.segundos:
        frame, t, _ = cam.read()
        if frame is None:
            break
        if out is None:                            # se graba a la resolución real
            out = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), config.FPS,
                                  (frame.shape[1], frame.shape[0]))
        times.append(t)
        out.write(frame)
        cv2.imshow("Grabando (ESC para terminar)", _preview(frame))
        if cv2.waitKey(1) & 0xFF == 27:
            break
    if out is not None:
        out.release()
    cam.release()
    cv2.destroyAllWindows()
    if len(times) > 1:
        t = np.array(times) - times[0]
        tpath = Path(a.salida).with_name(Path(a.salida).stem + "_tiempos.csv")
        tpath.write_text("cuadro,t\n" + "".join(f"{i},{x:.6f}\n" for i, x in enumerate(t)),
                         encoding="utf-8")
        fps = (len(t) - 1) / t[-1]
        print(f"{len(t)} cuadros en {t[-1]:.2f} s: {fps:.1f} fps reales. Tiempos en {tpath}")
        if fps < 25:
            print("Aviso: menos de 25 fps. Agrega luz para que la cámara use una exposición más corta.")


def cmd_rastrear(a):
    """Seguimiento sin interfaz: muestra el cuadro anotado y guarda el CSV."""
    from .calibration import Calibration
    from .pipeline import VisionPipeline, annotate_frame
    from .logger import DataLogger
    from .sources import CameraSource, FileSource
    cal = Calibration.load(a.calibracion)
    src = FileSource(a.ruta) if a.ruta else _open_camera(a.camara, a.resolucion, a.ajuste, cal)
    from .vision import ColorTracker
    from .config import TrackerParams
    lo, hi = cal.hsv or config.HSV_RANGES[config.BALL_COLOR]
    tracker = ColorTracker(TrackerParams(hsv_low=tuple(lo), hsv_high=tuple(hi)))
    pipe = VisionPipeline(cal, tracker, mode=a.modo, source_name=src.name)
    log = DataLogger()
    trail = []
    while True:
        frame, t, truth = src.read()
        if frame is None:
            break
        s = pipe.process(frame, t, truth)
        log.append(s)
        if not np.isnan(s.x):
            trail.append((s.x, s.y, s.z))
        if not a.sin_ventana:
            cv2.imshow("VectorFieldSim 3D - rastreo (ESC para terminar)",
                       _preview(annotate_frame(frame, pipe, s, trail[-120:])))
            if cv2.waitKey(1) & 0xFF == 27:
                break
    src.release()
    cv2.destroyAllWindows()
    log.to_csv(a.csv)
    det = sum(s.detectada for s in log.samples)
    print(f"{len(log)} cuadros, {det} con detección, {np.nanmean(log.col('ms')):.1f} ms por cuadro")
    print(f"Datos guardados en {a.csv}")


def cmd_estatica(a):
    """Prueba estática: pelota quieta en puntos medidos con regla (Tabla 15)."""
    from .calibration import Calibration
    from .vision import ColorTracker
    from .config import TrackerParams
    from . import static_test as st
    cal = Calibration.load(a.calibracion)
    if cal.H is None:
        raise SystemExit("La calibración no tiene plano: calibra el plano primero (asistente, pestaña 3).")
    pts = st.parse_points(a.puntos) if a.puntos else st.default_points(cal.plane_w, cal.plane_h)
    r = cal.ball_diameter / 2
    print(f"Prueba estática con {len(pts)} puntos. Origen: centro de M1; x hacia M2, y hacia M4.")
    print("Marca cada punto en la pared y pega la pelota (con plastilina o cinta doble cara) con su")
    print("CENTRO sobre la marca. Puntos (m):")
    for k, (x, y) in enumerate(pts, 1):
        print(f"  {k}: x = {x:.3f}  y = {y:.3f}")
    lo, hi = cal.hsv or config.HSV_RANGES[config.BALL_COLOR]
    tr = ColorTracker(TrackerParams(hsv_low=tuple(lo), hsv_high=tuple(hi)))
    cam = _open_camera(a.camara, a.resolucion, a.ajuste, cal)
    results = []
    k = 0
    win = "VectorFieldSim 3D - prueba estatica"
    while k < len(pts):
        frame, _, _ = cam.read()
        if frame is None:
            break
        if tr.exclude is None and tr.p.hsv_low[2] < 50:            # pelota oscura
            tr.exclude = cal.marker_exclusion_mask((frame.shape[1], frame.shape[0]))
        x, y = pts[k]
        vis = frame.copy()
        th = max(2, frame.shape[1] // 500)
        u, v = cal.world_to_px([[x, y, r]])[0]
        cv2.drawMarker(vis, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 40, th)
        det = tr.detect(frame)
        msg = f"Punto {k + 1}/{len(pts)}: x={x:.3f} y={y:.3f} m"
        if det is not None:
            cv2.circle(vis, (int(det.u), int(det.v)), int(det.radius_px), (0, 255, 0), th)
            m = cal.px_to_world(det.u, det.v, mode=a.modo)
            msg += f" | medido {m[0]:.3f}, {m[1]:.3f} ({1000 * np.hypot(m[0] - x, m[1] - y):.1f} mm)"
        else:
            msg += " | sin pelota"
        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, "ESPACIO = medir   S = saltar   ESC = terminar", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, _preview(vis))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("s"), ord("S")):
            print(f"  punto {k + 1}: saltado")
            k += 1
        elif key == 32:
            frames = []
            while len(frames) < a.cuadros:
                f, _, _ = cam.read()
                if f is None:
                    break
                frames.append(f)
            res = st.measure_point(cal, tr, frames, (x, y), mode=a.modo)
            if res is None or res.n < a.cuadros // 2:
                print(f"  punto {k + 1}: no se detectó la pelota en suficientes cuadros; repite")
                continue
            results.append(res)
            print(f"  punto {k + 1}: medido ({res.x_med:.4f}, {res.y_med:.4f}) m · error "
                  f"{res.err_mm:.2f} mm · dispersión {res.std_mm:.2f} mm ({res.n} cuadros)")
            k += 1
    cam.release()
    cv2.destroyAllWindows()
    if not results:
        print("No se midió ningún punto.")
        return
    path = st.save_csv(a.csv, results)
    s = st.summarize(results)
    print(f"\nRMSE {s['rmse_mm']:.2f} mm · máximo {s['max_mm']:.2f} mm · sesgo medio "
          f"({s['sesgo_x_mm']:+.2f}, {s['sesgo_y_mm']:+.2f}) mm con {s['puntos']} puntos")
    print(f"Tabla 15, «RMSE de la prueba estática»: {s['rmse_mm']:.2f} mm → "
          + ("CUMPLE (< 2 mm)" if s["cumple"] else "NO CUMPLE (criterio: < 2 mm)"))
    print(f"Datos en {path}")


def cmd_patrones(a):
    from .patterns import make_printables
    path = make_printables(a.salida)
    print(f"PDF imprimible: {path} (imprime al 100 %, sin ajustar a la página)")


def cmd_experimentos(a):
    from .experiments import run_all
    run_all(a.salida)


def cmd_camaras(a):
    from .sources import list_cameras
    print("Probando cámaras y resoluciones (tarda unos segundos)...")
    cams = list_cameras(a.maximo)
    if not cams:
        print("No se encontró ninguna cámara. Revisa la conexión o cierra otros programas que la usen.")
        return
    for i, modes in cams:
        print(f"Cámara --camara {i}:")
        for w, h, fps, codec, api in modes:
            nota = []
            if w < config.FRAME_W:
                nota.append("menos de 1280 × 720")
            if fps < 25:
                nota.append("menos de 25 fps con esta luz")
            print(f"    --resolucion {w}x{h}   ~{fps:.0f} fps   {codec} {api}"
                  + (f"   ({'; '.join(nota)})" if nota else ""))
    print("Elige la resolución más alta que mantenga unos 30 fps.")
    if a.ver:
        for i, *_ in cams:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if __import__("os").name == "nt" else cv2.CAP_ANY)
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imshow(f"Camara {i} (cualquier tecla para seguir)", _preview(frame))
                cv2.waitKey(0)
        cv2.destroyAllWindows()


def cmd_calibrar(a):
    from .calib_wizard import run_wizard
    if a.ajuste is not None:
        config.CAMERA_WARMUP_S = a.ajuste
    run_wizard(a.calibracion, a.camara, a.resolucion)


def cmd_gui(a):
    from .gui import run_gui
    if a.ajuste is not None:
        config.CAMERA_WARMUP_S = a.ajuste
    run_gui(a.calibracion, a.camara, a.resolucion)


def main(argv=None):
    p = argparse.ArgumentParser(prog="vectorfieldsim", description="VectorFieldSim 3D")
    sub = p.add_subparsers(dest="cmd")
    g = sub.add_parser("gui")
    g.add_argument("--calibracion", default="calibration.json")
    g.add_argument("--camara", type=int, default=0, help="índice de la cámara (ver: camaras)")
    c = sub.add_parser("calibrar", help="asistente de calibración con ventana")
    c.add_argument("--camara", type=int, default=0)
    c.add_argument("--calibracion", default="calibration.json")
    c = sub.add_parser("camaras")
    c.add_argument("--maximo", type=int, default=6, help="índices a probar (0 a maximo-1)")
    c.add_argument("--ver", action="store_true", help="muestra un cuadro de cada cámara")
    c = sub.add_parser("calibrar-camara")
    c.add_argument("--camara", type=int, default=0)
    c.add_argument("--salida", default="calibration.json")
    c = sub.add_parser("calibrar-plano")
    c.add_argument("--camara", type=int, default=None,
                   help="índice (predeterminado: el guardado en la calibración, o 0)")
    c.add_argument("--calibracion", default="calibration.json")
    c = sub.add_parser("calibrar-tamano")
    c.add_argument("--camara", type=int, default=None,
                   help="índice (predeterminado: el guardado en la calibración, o 0)")
    c.add_argument("--calibracion", default="calibration.json")
    c = sub.add_parser("grabar")
    c.add_argument("--camara", type=int, default=None,
                   help="índice (predeterminado: el guardado en la calibración, o 0)")
    c.add_argument("--salida", default="prueba.mp4")
    c.add_argument("--calibracion", default="calibration.json")
    c.add_argument("--segundos", type=float, default=10)
    c = sub.add_parser("rastrear")
    c.add_argument("--camara", type=int, default=None,
                   help="índice (predeterminado: el guardado en la calibración, o 0)")
    c.add_argument("--ruta", help="video grabado (si no se da, usa la cámara)")
    c.add_argument("--calibracion", default="calibration.json")
    c.add_argument("--modo", choices=["plano", "homografia", "3d"], default="plano")
    c.add_argument("--csv", default="resultados/rastreo.csv")
    c.add_argument("--sin-ventana", action="store_true")
    c = sub.add_parser("estatica", help="prueba estática: pelota quieta en puntos medidos")
    c.add_argument("--camara", type=int, default=None)
    c.add_argument("--calibracion", default="calibration.json")
    c.add_argument("--puntos", default=None,
                   help="puntos en m, 'x,y;x,y;...' (predeterminado: rejilla de 3 x 3)")
    c.add_argument("--cuadros", type=int, default=20, help="cuadros promediados por punto")
    c.add_argument("--modo", choices=["plano", "homografia"], default="plano")
    c.add_argument("--csv", default="resultados/prueba_estatica.csv")
    c = sub.add_parser("patrones")
    c.add_argument("--salida", default="patrones_calibracion.pdf")
    c = sub.add_parser("experimentos")
    c.add_argument("--salida", default="resultados")
    for name, sp in sub.choices.items():
        if name not in ("patrones", "experimentos", "camaras"):
            sp.add_argument("--resolucion", type=parse_res, default=None,
                            help=f"ANCHOxALTO de la cámara (predeterminada: "
                                 f"{config.CAMERA_RESOLUTION[0]}x{config.CAMERA_RESOLUTION[1]})")
            sp.add_argument("--sistema", choices=["auto", "dshow", "msmf"], default=None,
                            help="sistema de captura en Windows (predeterminado: auto)")
            sp.add_argument("--ajuste", type=float, default=None,
                            help=f"segundos para que la cámara se ajuste a la luz antes de usarla "
                                 f"(predeterminado: {config.CAMERA_WARMUP_S:g}; 0 = sin espera)")
    a = p.parse_args(argv)
    if getattr(a, "sistema", None):
        config.CAMERA_BACKEND = a.sistema
    handlers = {"gui": cmd_gui, "calibrar": cmd_calibrar, "camaras": cmd_camaras, "calibrar-camara": cmd_calibrar_camara,
                "calibrar-plano": cmd_calibrar_plano, "calibrar-tamano": cmd_calibrar_tamano,
                "grabar": cmd_grabar, "rastrear": cmd_rastrear, "patrones": cmd_patrones,
                "estatica": cmd_estatica,
                "experimentos": cmd_experimentos}
    if a.cmd is None:
        a = p.parse_args(["gui"])
    handlers[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
