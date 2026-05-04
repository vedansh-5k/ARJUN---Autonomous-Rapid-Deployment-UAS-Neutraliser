from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import math
import numpy as np

# ================================================================
# tracker.py — ARJUN — DISC-14 Challenge 20 — FINAL VERSION
# DeepSORT + Lucas-Kanade Optical Flow velocity
# Exponential smoothing on velocity — no flicker
# ================================================================

class DroneTracker:

    def __init__(self):
        # n_init=2: confirm after 2 frames (faster than 3)
        self.tracker   = DeepSort(max_age=50, n_init=2)
        self.prev_pos  = {}
        self.vel_hist  = {}   # smoothed velocity history
        self.track_lbl = {}
        self.prev_gray = None
        self.lk_params = dict(
            winSize  = (21, 21),
            maxLevel = 3,
            criteria = (cv2.TERM_CRITERIA_EPS |
                        cv2.TERM_CRITERIA_COUNT, 20, 0.01))

    # ----------------------------------------------------------
    def update(self, dets, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Convert detections to DeepSORT format
        ds = [([d[0], d[1], d[2]-d[0], d[3]-d[1]],
               d[4], d[5]) for d in dets]

        raw = self.tracker.update_tracks(ds, frame=frame)
        active = []

        for t in raw:
            if not t.is_confirmed():
                continue

            tid  = int(t.track_id)
            ltrb = t.to_ltrb()
            x1, y1 = int(ltrb[0]), int(ltrb[1])
            x2, y2 = int(ltrb[2]), int(ltrb[3])
            cx, cy = (x1+x2)/2.0, (y1+y2)/2.0

            # Optical flow velocity measurement
            vx, vy = 0.0, 0.0
            if self.prev_gray is not None and tid in self.prev_pos:
                px, py = self.prev_pos[tid]
                pt = np.array([[[float(px), float(py)]]],
                               dtype=np.float32)
                npt, st, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray,
                    pt, None, **self.lk_params)
                if st is not None and st[0][0] == 1:
                    vx = float(npt[0][0][0] - px)
                    vy = float(npt[0][0][1] - py)

            # Exponential moving average for smooth velocity
            if tid not in self.vel_hist:
                self.vel_hist[tid] = (vx, vy)
            else:
                pvx, pvy = self.vel_hist[tid]
                vx = 0.65*vx + 0.35*pvx
                vy = 0.65*vy + 0.35*pvy
                self.vel_hist[tid] = (vx, vy)

            self.prev_pos[tid] = (cx, cy)

            # Get label
            lbl = "DRONE"
            if hasattr(t, 'det_class') and t.det_class:
                lbl = "DRONE"   # always show DRONE not raw class
                self.track_lbl[tid] = lbl
            elif tid in self.track_lbl:
                lbl = self.track_lbl[tid]

            active.append([x1, y1, x2, y2, tid, vx, vy, lbl])

        self.prev_gray = gray.copy()
        return active

    # ----------------------------------------------------------
    def draw_tracks(self, frame, tracks):
        for t in tracks:
            x1, y1, x2, y2, tid, vx, vy, lbl = t

            # Green tracking box
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

            # ID label
            cv2.putText(frame, f"DRONE #{tid}",
                       (x1, y1-8),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.72, (0,255,0), 2)

            cx, cy = int((x1+x2)/2), int((y1+y2)/2)
            spd = math.sqrt(vx**2 + vy**2)

            # Velocity arrow
            if spd > 0.5:
                ax = int(cx + vx*14)
                ay = int(cy + vy*14)
                cv2.arrowedLine(frame, (cx,cy), (ax,ay),
                               (0,255,255), 2, tipLength=0.4)

                # Direction text
                dirs = []
                if vx >  2.0: dirs.append("RIGHT")
                elif vx < -2.0: dirs.append("LEFT")
                if vy >  2.0: dirs.append("DOWN")
                elif vy < -2.0: dirs.append("UP")
                if dirs:
                    cv2.putText(frame, "+".join(dirs),
                               (x1, y2+18),
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.52, (0,255,255), 1)

            # Speed readout
            cv2.putText(frame,
                f"v:{spd:.1f}px/f",
                (x1, y2+36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (120,255,200), 1)

        return frame