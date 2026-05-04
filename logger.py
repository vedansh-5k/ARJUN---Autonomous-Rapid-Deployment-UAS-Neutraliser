import os
from datetime import datetime

# ================================================================
# logger.py — ARJUN — DISC-14 Challenge 20 — FINAL VERSION
# ================================================================

class EventLogger:

    def __init__(self):
        os.makedirs('logs', exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = f'logs/arjun_log_{ts}.txt'
        self.fh = open(self.filename, 'w')
        self._w('=== ARJUN DRONE CATCHER — DISC-14 Challenge 20 ===')
        self._w('=== DTU Delhi — iDEX Application ===')
        self._w(f'Session: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        self._w('Detection methods: YOLOv8-AI + Dense-Farneback + LK-Sparse')
        self._w('='*55)
        print(f'Logging to: {self.filename}')

    def _w(self, msg):
        ts   = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        line = f'[{ts}] {msg}'
        self.fh.write(line + '\n')
        self.fh.flush()

    def log_system(self, msg):
        self._w(f'SYSTEM | {msg}')

    def log_fire(self, tid):
        self._w(f'NET FIRED | Drone #{int(tid)} | AUTONOMOUS INTERCEPT')

    def log_detection(self, i):
        self._w(
            f"DRONE | #{i['tid']} | Method:{i['label']} | "
            f"Dist:{i['dist_m']}m | Pan:{i['pan']}deg | "
            f"Tilt:{i['tilt']}deg | Dir:{i['direction']} | "
            f"Threat:{i['threat']} | NetETA:{i['time_s']}s | "
            f"Speed:{i['speed_px']}px/f")

    def close(self):
        self._w('=== SESSION ENDED ===')
        self.fh.close()
        print(f'Log saved: {self.filename}')