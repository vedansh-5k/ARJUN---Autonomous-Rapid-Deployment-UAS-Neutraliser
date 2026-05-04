import cv2
import math

# ================================================================
# intercept.py — ARJUN — DISC-14 Challenge 20 — FINAL VERSION
# Physics-based intercept calculation
# Threat levels: CRITICAL / HIGH / MEDIUM / LOW
# int(tid) used everywhere — no more TypeError ever
# ================================================================

class InterceptCalculator:

    def __init__(self):
        self.net_speed   = 28.0   # net projectile speed m/s
        self.fov_h       = 60.0   # camera horizontal FOV degrees
        self.fov_v       = 45.0   # camera vertical FOV degrees
        self.drone_w     = 0.50   # assumed drone width metres
        self.fps         = 30.0

    # ----------------------------------------------------------
    def calculate(self, track, fw, fh):
        x1, y1, x2, y2, tid, vx, vy, lbl = track
        tid = int(tid)  # ALWAYS int — prevents all TypeError

        cx = (x1+x2) / 2.0
        cy = (y1+y2) / 2.0
        pw = max(x2-x1, 1)

        # Distance from apparent pixel width
        focal  = fw / (2.0 * math.tan(math.radians(self.fov_h/2.0)))
        dist_m = max(0.5, min(500.0, (self.drone_w * focal) / pw))

        # Time for net to reach target
        time_s = dist_m / self.net_speed
        ff     = time_s * self.fps

        # Predicted intercept position
        ix = max(0.0, min(float(fw), cx + vx * ff))
        iy = max(0.0, min(float(fh), cy + vy * ff))

        # Aim angles from camera centre
        pan  = ((ix - fw/2.0) / fw) * self.fov_h
        tilt = ((fh/2.0 - iy) / fh) * self.fov_v

        # Direction string
        dirs = []
        if   vx >  2.0: dirs.append("MOVING RIGHT")
        elif vx < -2.0: dirs.append("MOVING LEFT")
        if   vy >  2.0: dirs.append("MOVING DOWN")
        elif vy < -2.0: dirs.append("MOVING UP")
        if not dirs:    dirs.append("STATIONARY")

        # Threat level
        if   dist_m <  5:  threat = "CRITICAL"
        elif dist_m < 15:  threat = "HIGH"
        elif dist_m < 50:  threat = "MEDIUM"
        else:              threat = "LOW"

        spd = math.sqrt(vx**2 + vy**2)

        return {
            'tid':       tid,
            'label':     lbl,
            'cx':        cx,      'cy':      cy,
            'ix':        ix,      'iy':      iy,
            'pan':       round(pan,   1),
            'tilt':      round(tilt,  1),
            'dist_m':    round(dist_m, 1),
            'time_s':    round(time_s,  2),
            'direction': " + ".join(dirs),
            'speed_px':  round(spd, 1),
            'threat':    threat,
        }

    # ----------------------------------------------------------
    def draw(self, frame, info):
        cx  = int(info['cx']);  cy  = int(info['cy'])
        ix  = int(info['ix']);  iy  = int(info['iy'])
        tid = int(info['tid'])
        thr = info['threat']

        # Colour by threat
        tcol = {
            'CRITICAL': (0,   0, 255),
            'HIGH':     (0,  60, 255),
            'MEDIUM':   (0, 140, 255),
            'LOW':      (0, 200, 150),
        }.get(thr, (0, 120, 255))

        # Line from drone to intercept point
        cv2.line(frame, (cx,cy), (ix,iy), tcol, 2)

        # Intercept crosshair
        s = 17
        cv2.line(frame,   (ix-s, iy), (ix+s, iy), tcol, 2)
        cv2.line(frame,   (ix, iy-s), (ix, iy+s), tcol, 2)
        cv2.circle(frame, (ix, iy),   s+8,        tcol, 1)

        # Data readout
        row = 65 + (tid % 8) * 18   # tid is always int
        cv2.putText(frame,
            f"#{tid} Pan:{info['pan']}d  "
            f"Tilt:{info['tilt']}d  "
            f"Dist:{info['dist_m']}m  "
            f"[{thr}]  {info['direction']}",
            (10, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48, tcol, 1)

        return frame