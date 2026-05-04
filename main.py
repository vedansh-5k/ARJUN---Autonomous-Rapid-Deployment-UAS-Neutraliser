import cv2
import time
import threading
import math

from detector  import DroneDetector
from tracker   import DroneTracker
from intercept import InterceptCalculator
from logger    import EventLogger

# ================================================================
# main.py — ARJUN — DISC-14 Challenge 20 — FINAL VERSION
#
# RUN: python main.py
#
# KEYS:
#   Q = Quit
#   S = Screenshot
#   F = Fire net (simulation / hardware trigger)
#   M = Toggle motion detection (Dense + Sparse flow)
#   V = Toggle dense flow colour overlay (SEE THE SCANNING NET)
#   + = More sensitive (lower threshold)
#   - = Less sensitive
#   B = Test beep
#   A = Toggle auto-fire mode (autonomous)
#   D = Toggle debug panel
# ================================================================


def _beep_thread(freq1, freq2):
    try:
        import winsound
        winsound.Beep(freq1, 200)
        time.sleep(0.06)
        winsound.Beep(freq2, 150)
    except Exception:
        pass


def beep(double=False):
    f2 = 1800 if double else 1400
    threading.Thread(
        target=_beep_thread,
        args=(1400, f2),
        daemon=True).start()


def main():
    print("=" * 60)
    print("  ARJUN — AUTONOMOUS DRONE CATCHER")
    print("  DISC-14 Challenge 20 — iDEX India")
    print("  Detection: YOLOv8-AI + Dense-Flow + Sparse-Flow")
    print("=" * 60)
    print("  Q=Quit  S=Screenshot  F=Fire  M=Motion  V=FlowViz")
    print("  +=Sensitive  -=Less  B=Beep  A=AutoFire  D=Debug")
    print("=" * 60)

    detector  = DroneDetector()
    tracker   = DroneTracker()
    intercept = InterceptCalculator()
    logger    = EventLogger()
    logger.log_system("ARJUN system started")
    logger.log_system("Detection: YOLOv8(airplane/bird/kite) + "
                      "Dense-Farneback + LK-Sparse")

    # ── Find camera ──────────────────────────────────────────
    camera = None
    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            camera = cap
            print(f"Camera found at index {idx}")
            break
        cap.release()

    if camera is None:
        print("ERROR: No camera found. Plug in webcam and retry.")
        return

    # Try 720p for better detection
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    fw = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera ready: {fw}x{fh}")
    logger.log_system(f"Camera {fw}x{fh}")

    # ── State variables ──────────────────────────────────────
    fps_timer  = time.time()
    fps_count  = 0
    fps_display = 0
    shot_count  = 0
    fire_frames = 0
    beep_cooldown = 0
    session_max   = 0
    show_debug    = True
    auto_fire     = False   # A key toggles this

    print("\nREADY. Instructions:")
    print("  1. For AI detection: Show a kite/bird/airplane image on phone")
    print("  2. For motion: Press M, wait 3s, then MOVE object slowly")
    print("  3. Press V to see the optical flow colour scanning net")
    print("  4. Press + if nothing detects (lower threshold)")
    print()

    while True:
        ok, frame = camera.read()
        if not ok:
            time.sleep(0.05)
            continue

        # ── DETECT ───────────────────────────────────────────
        dets   = detector.detect(frame)

        # ── TRACK ────────────────────────────────────────────
        tracks = tracker.update(dets, frame)

        # ── INTERCEPT + LOG ──────────────────────────────────
        intercepts = []
        for t in tracks:
            info = intercept.calculate(t, fw, fh)
            intercepts.append(info)
            logger.log_detection(info)

        # ── AUTO-FIRE (autonomous mode — A key) ──────────────
        if auto_fire and fire_frames == 0:
            for info in intercepts:
                if info['threat'] in ('CRITICAL', 'HIGH'):
                    fire_frames = 30
                    logger.log_fire(info['tid'])
                    beep(double=True)
                    print(f"AUTO-FIRE: Drone #{info['tid']} "
                          f"at {info['dist_m']}m [{info['threat']}]")
                    break

        # ── BEEP ALERT ───────────────────────────────────────
        if len(tracks) > 0 and beep_cooldown <= 0:
            beep()
            beep_cooldown = 45
        if beep_cooldown > 0:
            beep_cooldown -= 1
        if len(tracks) > session_max:
            session_max = len(tracks)

        # ── DRAW ALL ─────────────────────────────────────────
        # Note: draw_boxes handles V key flow overlay internally
        frame = detector.draw_boxes(frame, dets)
        frame = tracker.draw_tracks(frame, tracks)
        for info in intercepts:
            frame = intercept.draw(frame, info)

        # ── FPS COUNTER ──────────────────────────────────────
        fps_count += 1
        if time.time() - fps_timer >= 1.0:
            fps_display = fps_count
            fps_count   = 0
            fps_timer   = time.time()

        # ── STATUS BAR (top) ─────────────────────────────────
        cv2.rectangle(frame, (0,0), (fw, 54), (0,0,0), -1)
        conf_pct = int(detector.conf_threshold * 100)
        mot_str  = "ON " if detector.use_motion else "OFF"
        af_str   = "AUTO" if auto_fire else "MANUAL"
        flow_str = "ON" if detector.show_flow else "OFF"
        cv2.putText(frame,
            f"ARJUN | FPS:{fps_display} | "
            f"DRONES:{len(tracks)} | "
            f"Conf:{conf_pct}% | "
            f"Motion:{mot_str} | "
            f"Flow:{flow_str} | "
            f"Fire:{af_str}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,255,0), 2)
        cv2.putText(frame,
            "Q=Quit  S=Save  F=Fire  M=Motion  "
            "V=FlowViz  +=More  -=Less  A=Auto  B=Beep",
            (8, 44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.37, (140,140,140), 1)

        # ── DRONE ALERT BANNER ───────────────────────────────
        if len(tracks) > 0:
            threats  = [i['threat'] for i in intercepts]
            top_thr  = ('CRITICAL' if 'CRITICAL' in threats else
                        'HIGH'     if 'HIGH'     in threats else
                        'MEDIUM'   if 'MEDIUM'   in threats else 'LOW')
            ban_col  = {
                'CRITICAL': (0,   0, 200),
                'HIGH':     (0,  50, 200),
                'MEDIUM':   (20, 100, 180),
                'LOW':      (0, 130,  80),
            }[top_thr]
            cv2.rectangle(frame, (0,55), (fw, 102), ban_col, -1)
            cv2.putText(frame,
                f"DRONE DETECTED — {len(tracks)} TARGET(S) — "
                f"THREAT: {top_thr} — TRACKING ACTIVE",
                (8, 87),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255,255,255), 2)

        # ── MOTION WARMUP MESSAGE ────────────────────────────
        elif detector.use_motion and detector.frame_count < detector.warmup:
            remaining = detector.warmup - detector.frame_count
            cv2.rectangle(frame, (0,55), (fw,102), (20,20,60), -1)
            cv2.putText(frame,
                f"Motion learning background... "
                f"{remaining} frames remaining. Hold still.",
                (8, 87),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200,200,200), 1)

        # ── DEBUG PANEL (bottom) ─────────────────────────────
        if show_debug:
            y0 = fh - 100
            cv2.rectangle(frame, (0, y0), (fw, fh), (10,10,10), -1)

            # Sensitivity bar
            bar_w = int((1.0 - detector.conf_threshold) * (fw - 20))
            cv2.rectangle(frame, (10, y0+6), (10+bar_w, y0+17),
                         (0,180,0), -1)
            cv2.putText(frame,
                f"AI Sensitivity: {100-conf_pct}%  "
                f"(press + to increase, - to decrease)",
                (10, y0+32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200,200,200), 1)

            # Detection status
            if len(dets) == 0:
                hint = ("No drone detected. Tips: "
                        "1) Show kite/bird/plane image on phone  "
                        "2) Press +  "
                        "3) Press M then move object slowly")
                cv2.putText(frame, hint, (10, y0+52),
                           cv2.FONT_HERSHEY_SIMPLEX,
                           0.38, (0,100,255), 1)
            else:
                methods = list(set([d[5] for d in dets]))
                cv2.putText(frame,
                    f"DETECTED via: {', '.join(methods)} — "
                    f"tracking + logging active",
                    (10, y0+52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0,255,120), 1)

            cv2.putText(frame,
                f"Session detections:{detector.total_dets}  "
                f"Max simultaneous:{session_max}  "
                f"Log:{logger.filename.split('/')[-1]}",
                (10, y0+74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,100,100), 1)

        # ── CENTRE CROSSHAIR ─────────────────────────────────
        cv2.drawMarker(frame, (fw//2, fh//2),
                      (50,50,50), cv2.MARKER_CROSS, 40, 1)

        # ── FIRE FLASH ───────────────────────────────────────
        if fire_frames > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0), (fw,fh), (0,0,180), -1)
            cv2.addWeighted(overlay, 0.40, frame, 0.60, 0, frame)
            cv2.putText(frame, ">>> NET FIRED <<<",
                       (fw//2 - 165, fh//2),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.5, (255,255,255), 3)
            if tracks:
                cv2.putText(frame,
                    f"TARGET: DRONE #{tracks[0][4]}  "
                    f"[{intercepts[0]['threat'] if intercepts else ''}]",
                    (fw//2 - 130, fh//2 + 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (255,220,0), 2)
            fire_frames -= 1

        # ── SHOW FRAME ───────────────────────────────────────
        cv2.imshow("ARJUN — Drone Catcher | DISC-14 Ch.20", frame)

        # ── KEY HANDLER ──────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q')):
            logger.log_system("Quit by user")
            break

        elif key in (ord('s'), ord('S')):
            shot_count += 1
            fn = f"screenshot_{shot_count:03d}.jpg"
            cv2.imwrite(fn, frame)
            logger.log_system(f"Screenshot saved: {fn}")
            print(f"Screenshot saved: {fn}")

        elif key in (ord('f'), ord('F')):
            fire_frames = 30
            tid = int(tracks[0][4]) if tracks else 0
            logger.log_fire(tid)
            beep(double=True)
            print(f"NET FIRED at Drone #{tid}!")

        elif key in (ord('+'), ord('=')):
            detector.conf_threshold = max(0.03,
                detector.conf_threshold - 0.05)
            print(f"AI threshold: {int(detector.conf_threshold*100)}% "
                  f"(sensitivity: {100-int(detector.conf_threshold*100)}%)")

        elif key in (ord('-'), ord('_')):
            detector.conf_threshold = min(0.90,
                detector.conf_threshold + 0.05)
            print(f"AI threshold: {int(detector.conf_threshold*100)}%")

        elif key in (ord('m'), ord('M')):
            detector.use_motion = not detector.use_motion
            s = "ON" if detector.use_motion else "OFF"
            logger.log_system(f"Motion detection: {s}")
            print(f"Motion detection: {s}")
            if detector.use_motion:
                print("  Hold camera still for 3 seconds (background learning)")
                print("  Then slowly move a object in front of camera")
                print("  Press V to see the motion scanning overlay")

        elif key in (ord('v'), ord('V')):
            # === V KEY — TOGGLE FLOW OVERLAY ===
            detector.show_flow = not detector.show_flow
            s = "ON" if detector.show_flow else "OFF"
            logger.log_system(f"Flow overlay: {s}")
            print(f"Dense optical flow overlay: {s}")
            if detector.show_flow and not detector.use_motion:
                print("  NOTE: Also press M to enable motion detection")
                print("  for the flow overlay to show coloured movement")

        elif key in (ord('b'), ord('B')):
            beep(double=True)
            print("Beep!")

        elif key in (ord('a'), ord('A')):
            auto_fire = not auto_fire
            s = "ON — system will fire autonomously" if auto_fire \
                else "OFF — manual fire only"
            logger.log_system(f"Auto-fire: {s}")
            print(f"Auto-fire mode: {s}")

        elif key in (ord('d'), ord('D')):
            show_debug = not show_debug

    # ── CLEANUP ──────────────────────────────────────────────
    camera.release()
    cv2.destroyAllWindows()
    logger.close()
    print(f"\nARJUN session ended.")
    print(f"Total detections: {detector.total_dets}")
    print(f"Log file: {logger.filename}")


if __name__ == '__main__':
    main()