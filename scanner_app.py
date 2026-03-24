"""
Student ID Scanner - Optimized Python Backend
===============================================
Optimizations:
  - Adaptive multi-strategy decoding (fast path first, heavy path only if needed)
  - Frame skipping to reduce CPU load while keeping responsiveness
  - Image pre-processing pipeline: contrast, sharpening, perspective hints
  - Threaded frame capture (prevents decode blocking the camera buffer)
  - Brightness auto-detection with on-screen guidance
  - Debounce + cooldown to avoid duplicate scans
  - Graceful camera fallback across multiple backends

Requirements:
    pip install opencv-python zxing-cpp flask flask-cors numpy

Usage:
    python scanner_app.py
"""

import threading
import time
import queue
from datetime import datetime

import cv2
import numpy as np
import zxingcpp
from flask import Flask, jsonify, request
from flask_cors import CORS

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────
INSTITUTION_NAME   = "Greenfield University"
CAMERA_INDEX       = 0
COOLDOWN_SECONDS   = 3       # seconds before same code can re-scan
MAX_LOG_ENTRIES    = 200
FRAME_WIDTH        = 640
FRAME_HEIGHT       = 480
DECODE_EVERY_N     = 2       # decode every Nth frame (1 = every frame, 2 = every other)
FRAME_QUEUE_SIZE   = 2       # keep buffer small so we always process the latest frame

# ─────────────────────────────────────────────────────────────────
# STUDENT DATABASE  — edit to add your real students
# ─────────────────────────────────────────────────────────────────
students_db = {
    "2402041122":  {"name": "Saswat Kumar Sahu",      "department": "Computer Science Engineering",     "year": 2},
    "2402041123":  {"name": "Subhran Samuel Kujur",   "department": "Computer Science and Engineering", "year": 2},
    "2402040039":  {"name": "Debidutta Sahoo",         "department": "Computer Science and Engineering", "year": 3},
    "2402041125":{"name": "Abhijit Sahu",            "department": "Computer Science and Engineering", "year": 1},
    "2402041151":{"name": "Sandeep Kumar Sahu",      "department": "Computer Science and Engineering", "year": 5},
}

# ─────────────────────────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────────────────────────
scan_log  = []
last_scan = {}
lock      = threading.Lock()

# ─────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────

def validate_student(code: str) -> dict:
    code = code.strip()
    if code in students_db:
        s = students_db[code]
        return {
            "status":     "GRANTED",
            "code":       code,
            "name":       s["name"],
            "department": s["department"],
            "year":       s["year"],
            "timestamp":  datetime.now().isoformat(),
        }
    return {
        "status":     "DENIED",
        "code":       code,
        "name":       "Unknown",
        "department": "—",
        "year":       "—",
        "timestamp":  datetime.now().isoformat(),
    }

def append_log(result: dict) -> None:
    with lock:
        last_scan.clear()
        last_scan.update(result)
        scan_log.insert(0, dict(result))
        if len(scan_log) > MAX_LOG_ENTRIES:
            scan_log.pop()

# ─────────────────────────────────────────────────────────────────
# IMAGE PRE-PROCESSING  — multiple strategies, fast → slow
# ─────────────────────────────────────────────────────────────────

def sharpen(img: np.ndarray) -> np.ndarray:
    """Unsharp mask — makes barcode edges crisper."""
    blur   = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, blur, -0.5, 0)

def clahe_enhance(gray: np.ndarray) -> np.ndarray:
    """CLAHE — fixes uneven lighting (shadows, glare on laminated cards)."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def build_decode_candidates(frame: np.ndarray):
    """
    Returns a list of image variants to try decoding, ordered cheapest → best.
    We stop as soon as one succeeds (fast path avoids unnecessary work).
    """
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpened  = sharpen(gray)
    enhanced   = clahe_enhance(gray)

    candidates = [
        # 1. Raw colour frame — fastest, works for clean well-lit cards
        frame,
        # 2. Plain grayscale — slightly faster decode
        gray,
        # 3. Sharpened grayscale — helps slightly blurry cards
        sharpened,
        # 4. CLAHE enhanced — fixes poor / uneven lighting
        enhanced,
        # 5. Sharpened + CLAHE combined
        sharpen(enhanced),
        # 6. Upscaled 1.5× — helps small or low-res barcodes
        cv2.resize(sharpened, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC),
        # 7. Upscaled 2× with CLAHE — last resort for tiny codes
        cv2.resize(enhanced,  None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
    ]
    return candidates, gray

def decode_barcodes(frame: np.ndarray):
    """Try each candidate until a barcode is found. Returns (results, strategy_index)."""
    candidates, gray = build_decode_candidates(frame)
    for idx, candidate in enumerate(candidates):
        results = zxingcpp.read_barcodes(candidate)
        if results:
            return results, idx
    return [], -1

# ─────────────────────────────────────────────────────────────────
# CAMERA OPEN  — tries multiple backends for Windows compatibility
# ─────────────────────────────────────────────────────────────────

def open_camera(index: int):
    backends = [
        ("DirectShow",      cv2.CAP_DSHOW),   # best on Windows
        ("MediaFoundation", cv2.CAP_MSMF),
        ("Default",         None),
    ]
    for label, backend in backends:
        cap = (cv2.VideoCapture(index, backend)
               if backend is not None
               else cv2.VideoCapture(index))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # minimal buffer = no stale frames
            cap.set(cv2.CAP_PROP_FPS,          30)
            print(f"[Scanner] Camera opened via {label}")
            return cap
        cap.release()
    return None

# ─────────────────────────────────────────────────────────────────
# HUD HELPERS  — on-screen feedback overlays
# ─────────────────────────────────────────────────────────────────

def brightness_warning(gray: np.ndarray) -> str | None:
    mean = gray.mean()
    if mean < 60:
        return "Too dark — add more light"
    if mean > 220:
        return "Too bright — reduce glare"
    return None

def draw_scan_guide(frame: np.ndarray) -> None:
    """Draw a targeting rectangle to show the user where to place the card."""
    h, w   = frame.shape[:2]
    margin = 80
    cv2.rectangle(frame,
                  (margin, margin),
                  (w - margin, h - margin),
                  (0, 200, 255), 1)

def draw_result_overlay(frame: np.ndarray, result: dict) -> None:
    status = result["status"]
    color  = (0, 220, 80) if status == "GRANTED" else (0, 0, 220)
    name   = result.get("name", "")
    dept   = result.get("department", "")

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(frame, status, (12, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.putText(frame, f"{name}  |  {dept}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

def draw_bounding_box(frame: np.ndarray, obj) -> None:
    p = obj.position
    pts = [
        (int(p.top_left.x),     int(p.top_left.y)),
        (int(p.top_right.x),    int(p.top_right.y)),
        (int(p.bottom_right.x), int(p.bottom_right.y)),
        (int(p.bottom_left.x),  int(p.bottom_left.y)),
    ]
    for i in range(4):
        cv2.line(frame, pts[i], pts[(i + 1) % 4], (0, 255, 100), 2)

# ─────────────────────────────────────────────────────────────────
# THREADED FRAME CAPTURE
# Separates camera reading from barcode decoding so slow decode
# never causes the camera buffer to fill up with stale frames.
# ─────────────────────────────────────────────────────────────────

class FrameGrabber(threading.Thread):
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap   = cap
        self.queue = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            # Drop old frame if queue is full — always keep the latest
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put(frame)

    def get_frame(self, timeout=0.1):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()

# ─────────────────────────────────────────────────────────────────
# MAIN SCAN LOOP
# ─────────────────────────────────────────────────────────────────

def scan_loop():
    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        print("[Scanner] ERROR: Could not open camera.")
        print("          Close Teams, Zoom, or any browser tab using the webcam, then retry.")
        with lock:
            last_scan.update({
                "status": "CAMERA_ERROR",
                "code": "", "name": "Camera unavailable",
                "department": "Close other apps using the webcam and restart",
                "year": "—", "timestamp": datetime.now().isoformat(),
            })
        return

    grabber        = FrameGrabber(cap)
    grabber.start()

    last_code      = None
    last_scan_time = 0.0
    last_result    = None
    result_expiry  = 0.0        # show last result overlay for 2 s
    frame_count    = 0

    print("[Scanner] Ready — hold a student ID card up to the camera.\n")

    while True:
        frame = grabber.get_frame()
        if frame is None:
            continue

        frame_count += 1
        display      = frame.copy()
        gray_display = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Scan guide box ──
        draw_scan_guide(display)

        # ── Brightness warning ──
        warn = brightness_warning(gray_display)
        if warn:
            cv2.putText(display, warn, (12, display.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)

        # ── Decode every Nth frame to save CPU ──
        now = time.time()
        if frame_count % DECODE_EVERY_N == 0:
            results, strategy = decode_barcodes(frame)

            for obj in results:
                code = obj.text.strip()
                if not code:
                    continue

                draw_bounding_box(display, obj)

                # Cooldown check
                if code == last_code and (now - last_scan_time) < COOLDOWN_SECONDS:
                    continue

                result         = validate_student(code)
                last_code      = code
                last_scan_time = now
                last_result    = result
                result_expiry  = now + 2.0

                append_log(result)
                print(f"[{result['timestamp']}] {result['status']} — "
                      f"{code} — {result['name']}  "
                      f"(strategy {strategy})")

        # ── Show result overlay for 2 seconds after a scan ──
        if last_result and now < result_expiry:
            draw_result_overlay(display, last_result)
        elif not warn:
            cv2.putText(display, "Show barcode / QR to camera",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (180, 180, 180), 1)

        cv2.imshow("Student ID Scanner  |  Q = quit", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    grabber.stop()
    cap.release()
    cv2.destroyAllWindows()

# ─────────────────────────────────────────────────────────────────
# FLASK REST API
# ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

@app.route("/api/last_scan")
def api_last_scan():
    with lock:
        return jsonify(last_scan if last_scan else {"status": "IDLE"})

@app.route("/api/log")
def api_log():
    limit = int(request.args.get("limit", 50))
    with lock:
        return jsonify(scan_log[:limit])

@app.route("/api/stats")
def api_stats():
    with lock:
        total   = len(scan_log)
        granted = sum(1 for s in scan_log if s["status"] == "GRANTED")
    return jsonify({
        "total": total, "granted": granted,
        "denied": total - granted,
        "institution": INSTITUTION_NAME,
    })

@app.route("/api/manual_scan", methods=["POST"])
def manual_scan():
    data = request.get_json(force=True)
    code = data.get("code", "").strip()
    if not code:
        return jsonify({"error": "No code provided"}), 400
    result = validate_student(code)
    append_log(result)
    return jsonify(result)

# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=scan_loop, daemon=True)
    t.start()

    print(f"\n{'=' * 50}")
    print(f"  {INSTITUTION_NAME} — Student ID Scanner")
    print(f"  API → http://localhost:5000")
    print(f"  Open scanner_ui.html in your browser")
    print(f"{'=' * 50}\n")

    app.run(host="0.0.0.0", port=5000, debug=False)
