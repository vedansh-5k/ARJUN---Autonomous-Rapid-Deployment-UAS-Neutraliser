from ultralytics import YOLO
import cv2
import numpy as np

# ================================================================
# detector.py — ARJUN — DISC-14 Challenge 20
# FINAL COMPLETE VERSION — ALL BUGS FIXED
#
# THREE METHODS:
# 1. YOLOv8 AI          — airplane/bird/kite shapes (drone-like)
# 2. Dense Farneback    — scans EVERY pixel like a scanning net
# 3. Lucas-Kanade Sparse — tracks specific feature points
#
# DEMO STRATEGY:
# - For AI detection: use class 33 (kite) — looks exactly like drone
# - For motion: physically move something in front of camera
# - V key: shows coloured flow overlay on screen (FIXED)
# ================================================================

class DroneDetector:

    def __init__(self):
        print("Loading YOLOv8 model...")
        try:
            self.model = YOLO('models/yolov8s.pt')
            print("Model loaded OK")
        except Exception as e:
            print(f"Model error: {e}")
            self.model = None

        # EXPANDED drone-like classes for better demo detection:
        # 4=airplane  14=bird  33=kite  35=baseball bat (shape)
        # Kite (33) looks most like a quadcopter drone from below
        self.target_classes = [4, 14, 33]
        self.conf_threshold = 0.08   # very sensitive for demo
        self.total_dets     = 0
        self.use_motion     = False
        self.frame_count    = 0
        self.warmup         = 45    # frames before motion activates

        # === Dense Optical Flow state ===
        self.prev_gray_dense = None
        self.flow_overlay    = None
        self.show_flow       = False  # toggle with V key — FIXED

        # === Sparse LK Optical Flow state ===
        self.prev_gray_sparse = None
        self.prev_pts         = None
        self.refresh_ct       = 0
        self.lk_params = dict(
            winSize  = (21, 21),
            maxLevel = 3,
            criteria = (cv2.TERM_CRITERIA_EPS |
                        cv2.TERM_CRITERIA_COUNT, 20, 0.01))
        self.feature_params = dict(
            maxCorners   = 100,
            qualityLevel = 0.15,
            minDistance  = 7,
            blockSize    = 7)

        # === Background subtractor (fallback) ===
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=100, detectShadows=False)

        # Size constraints
        self.min_area = 500
        self.max_area = 40000

    # ----------------------------------------------------------
    def detect(self, frame):
        self.frame_count += 1
        all_dets = []

        # ── METHOD 1: YOLOv8 AI ──────────────────────────────
        if self.model:
            results = self.model(frame, verbose=False)
            for box in results[0].boxes:
                conf   = float(box.conf[0])
                cls_id = int(box.cls[0])
                if conf < self.conf_threshold:
                    continue
                if cls_id not in self.target_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                all_dets.append([x1, y1, x2, y2, conf, "DRONE-AI"])
                self.total_dets += 1

        # ── MOTION METHODS (when M enabled) ──────────────────
        if self.use_motion:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if self.frame_count > self.warmup:
                # METHOD 2: Dense Farneback flow
                if self.prev_gray_dense is not None:
                    dense_dets = self._dense_flow(gray, frame)
                    for d in dense_dets:
                        if not self._overlaps(d, all_dets):
                            all_dets.append(d)

                # METHOD 3: Sparse LK flow
                if self.prev_gray_sparse is not None:
                    sparse_dets = self._sparse_flow(gray, frame)
                    for d in sparse_dets:
                        if not self._overlaps(d, all_dets):
                            all_dets.append(d)

            # Always update prev frames
            self.prev_gray_dense  = gray.copy()
            self.prev_gray_sparse = gray.copy()
            # Also feed background subtractor for warmup
            self.bg_sub.apply(frame)

        else:
            # Reset when motion is OFF
            self.prev_gray_dense  = None
            self.prev_gray_sparse = None
            self.prev_pts         = None
            self.flow_overlay     = None

        return all_dets

    # ----------------------------------------------------------
    def _dense_flow(self, gray, frame):
        """
        Farneback Dense Optical Flow — scans ENTIRE frame.
        Every pixel gets a motion vector (dx, dy).
        Creates a colour visualization when V is pressed.
        """
        dets = []
        h, w = gray.shape[:2]

        # Compute dense flow at every pixel
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray_dense, gray,
            None,
            pyr_scale  = 0.5,
            levels     = 3,
            winsize    = 13,
            iterations = 3,
            poly_n     = 5,
            poly_sigma = 1.1,
            flags      = 0)

        # Convert to magnitude and angle
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # === BUILD FLOW VISUALIZATION (for V key) ===
        # HSV: hue=direction, saturation=255, value=magnitude
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)  # hue 0-180
        hsv[..., 1] = 255
        # Normalize magnitude to 0-255
        mag_norm = np.clip(mag * 20, 0, 255).astype(np.uint8)
        hsv[..., 2] = mag_norm
        # Store as BGR for blending
        self.flow_overlay = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # === DETECT DRONES FROM FLOW ===
        # Global mean — if too high, camera is shaking
        global_mean = float(np.mean(mag))
        if global_mean > 12.0:
            return dets  # camera shake — ignore

        # Threshold: pixels moving significantly
        threshold = max(2.5, global_mean * 3.0)
        motion_mask = (mag > threshold).astype(np.uint8) * 255

        # Clean up mask
        k_open  = np.ones((5, 5), np.uint8)
        k_close = np.ones((11, 11), np.uint8)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN,  k_open)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, k_close)
        motion_mask = cv2.dilate(motion_mask, k_open, iterations=2)

        # Find moving regions
        contours, _ = cv2.findContours(
            motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(c)

            # Border filter
            mx = int(w * 0.08); my = int(h * 0.08)
            if (x < mx or y < my or
                (x+bw) > (w-mx) or (y+bh) > (h-my)):
                continue

            # Aspect ratio — drone is roughly square
            ratio = bw / max(bh, 1)
            if ratio < 0.25 or ratio > 4.0:
                continue

            # Compactness filter
            peri = cv2.arcLength(c, True)
            if peri > 0:
                compactness = (4 * np.pi * area) / (peri * peri)
                if compactness < 0.12:
                    continue

            # Mean speed in this region
            mean_spd = float(np.mean(mag[y:y+bh, x:x+bw]))
            conf = min(0.92, 0.55 + mean_spd / 20.0)

            dets.append([
                float(x), float(y),
                float(x+bw), float(y+bh),
                conf, "DRONE-DENSE"
            ])

        return dets

    # ----------------------------------------------------------
    def _sparse_flow(self, gray, frame):
        """
        Lucas-Kanade Sparse Optical Flow.
        Tracks specific corner features across frames.
        Fast, accurate for small objects.
        """
        dets = []
        h, w = gray.shape[:2]

        # Refresh feature points every 15 frames
        self.refresh_ct += 1
        if self.refresh_ct >= 15 or self.prev_pts is None:
            self.prev_pts = cv2.goodFeaturesToTrack(
                self.prev_gray_sparse,
                mask=None,
                **self.feature_params)
            self.refresh_ct = 0

        if self.prev_pts is None or len(self.prev_pts) == 0:
            return dets

        # Track points
        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray_sparse, gray,
            self.prev_pts, None, **self.lk_params)

        if new_pts is None or status is None:
            return dets

        # Get good (tracked) points — reshape to (N,2)
        mask        = status.ravel() == 1
        good_old    = self.prev_pts[mask].reshape(-1, 2)
        good_new    = new_pts[mask].reshape(-1, 2)

        if len(good_new) < 3:
            self.prev_pts = new_pts[mask].reshape(-1, 1, 2)
            return dets

        # Motion vectors
        dx     = good_new[:, 0] - good_old[:, 0]
        dy     = good_new[:, 1] - good_old[:, 1]
        speeds = np.sqrt(dx**2 + dy**2)

        # Camera shake check
        global_mean = float(np.mean(speeds))
        if global_mean > 12.0:
            self.prev_pts = new_pts[mask].reshape(-1, 1, 2)
            return dets

        # Find fast-moving points (relative to global mean)
        threshold    = max(2.0, global_mean * 2.5)
        moving_mask  = speeds > threshold
        moving_pts   = good_new[moving_mask].reshape(-1, 2)

        if len(moving_pts) < 3:
            self.prev_pts = new_pts[mask].reshape(-1, 1, 2)
            return dets

        # Bounding box around moving points
        x1 = float(np.min(moving_pts[:, 0])) - 20
        y1 = float(np.min(moving_pts[:, 1])) - 20
        x2 = float(np.max(moving_pts[:, 0])) + 20
        y2 = float(np.max(moving_pts[:, 1])) + 20

        bw   = x2 - x1
        bh   = y2 - y1
        area = bw * bh

        mx = int(w * 0.08); my = int(h * 0.08)
        ratio = bw / max(bh, 1)

        if (self.min_area < area < self.max_area and
            0.2 < ratio < 5.0 and
            x1 > mx and y1 > my and
            x2 < w-mx and y2 < h-my):

            mean_spd = float(np.mean(speeds[moving_mask]))
            conf = min(0.88, 0.48 + mean_spd / 25.0)
            dets.append([x1, y1, x2, y2, conf, "DRONE-SPARSE"])

        # Update points for next frame
        self.prev_pts = new_pts[mask].reshape(-1, 1, 2)
        return dets

    # ----------------------------------------------------------
    def _overlaps(self, nd, existing):
        for e in existing:
            if (min(nd[2], e[2]) - max(nd[0], e[0])) > 0 and \
               (min(nd[3], e[3]) - max(nd[1], e[1])) > 0:
                return True
        return False

    # ----------------------------------------------------------
    def draw_boxes(self, frame, dets):
        for det in dets:
            x1, y1, x2, y2, conf, label = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Colour by method
            if   "AI"     in label: col = (0, 255,   0)   # green
            elif "DENSE"  in label: col = (0, 220, 255)   # yellow-cyan
            elif "SPARSE" in label: col = (255, 200,  0)  # blue-cyan
            else:                   col = (0, 165, 255)   # orange

            cv2.rectangle(frame, (x1,y1), (x2,y2), col, 3)

            text = f"DRONE {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            cv2.rectangle(frame,
                         (x1, max(0, y1-th-10)),
                         (x1+tw+8, y1), col, -1)
            cv2.putText(frame, text, (x1+4, max(th, y1-4)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0,0,0), 2)

        # === V KEY FLOW OVERLAY — FIXED ===
        # This blends the coloured flow map onto the frame
        if self.show_flow and self.flow_overlay is not None:
            try:
                if self.flow_overlay.shape[:2] == frame.shape[:2]:
                    cv2.addWeighted(
                        self.flow_overlay, 0.45,
                        frame, 0.55,
                        0, frame)
                    # Add label
                    cv2.putText(frame,
                        "DENSE FLOW ACTIVE — colours show motion direction",
                        (10, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2)
            except Exception:
                pass

        return frame