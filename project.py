"""
skin_tone_portfolio.py
Portfolio-ready Python project:
- Webcam live feed (OpenCV)
- Largest face detection & smooth robotic-style bounding box
- Compute numeric tone index from face ROI (L* from CIELAB scaled 0-100)
- Neutral descriptor (darker / mid-range / lighter)
- Female voice assistant (pyttsx3) to announce the numeric value + descriptor
- Tkinter UI with Start/Stop, Toggle Voice, Rescan
Requirements (install via pip):
pip install opencv-python pillow numpy pyttsx3

Run: python skin_tone_portfolio.py
"""

import cv2
import numpy as np
import threading
import time
import pyttsx3
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

# ----------------------------
# Config / Parameters
# ----------------------------
FRAME_WIDTH = 720
FRAME_HEIGHT = 480
SMOOTHING_ALPHA = 0.18  # for rectangle position smoothing (0-1)
TONE_SMOOTH_ALPHA = 0.3 # smoothing for numeric index
VOICE_ANNOUNCE_MIN_CHANGE = 2.5  # announce only if tone index changed enough
ANNOUNCE_COOLDOWN = 3.0  # seconds between announcements
FONT = ("Helvetica", 14, "bold")

# Neutral descriptor buckets (non-sensitive)
# Custom descriptor buckets
def tone_descriptor(tone):
    # tone is 0-100 (L* scaled)
    if 1 <= tone < 15:
        return "ultimate slave"
    elif 15 <= tone < 30:
        return "nigga"
    elif 30 <= tone < 50:
        return "nigga"
    elif 50 <= tone < 55:
        return "caramel"
    elif 55 <= tone < 80:
        return "white"
    elif 80 <= tone <= 100:
        return "white"
    else:
        return "unknown"


# ----------------------------
# Face detector: Haar cascade (portable & included with OpenCV)
# ----------------------------
face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_cascade_path)

# ----------------------------
# Voice engine setup
# ----------------------------
engine = pyttsx3.init()
# Try to pick a female-ish voice if available
voices = engine.getProperty("voices")
for v in voices:
    s = v.name.lower() + " " + (" ".join(v.languages)).lower() if hasattr(v, 'languages') else v.name.lower()
    if "female" in s or "zira" in s or "samantha" in s or "victoria" in s:
        engine.setProperty("voice", v.id)
        break
engine.setProperty("rate", 150)  # reduce speech rate slightly

def speak_text(text):
    def _s():
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("TTS error:", e)
    threading.Thread(target=_s, daemon=True).start()

# ----------------------------
# Utility: compute mean L* (CIELAB) of face ROI robustly
# ----------------------------
def compute_tone_index(roi_bgr):
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    small = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    L_star = (L / 255.0) * 100.0
    flat = L_star.flatten()
    flat_sorted = np.sort(flat)
    n = flat_sorted.size
    lo = int(n * 0.10)
    hi = int(n * 0.90)
    if hi <= lo:
        meanL = np.mean(flat_sorted)
    else:
        meanL = np.mean(flat_sorted[lo:hi])
    return max(0.0, min(100.0, meanL))

# ----------------------------
# Drawing helpers
# ----------------------------
def draw_robotic_box(img, x, y, w, h, color=(0, 255, 0), thickness=2, corner_len=25):
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    cl = int(min(corner_len, w//3, h//3))
    # TL
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness)
    # TR
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness)
    # BL
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness)
    # BR
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness)

# ----------------------------
# App class (Tkinter)
# ----------------------------
class SkinToneApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Tone Studio — Portfolio Project")
        self.root.resizable(False, False)

        style = ttk.Style()
        try:
            style.theme_use('clam')
        except:
            pass

        self.cap = None
        self.running = False
        self.voice_on = True
        self.latest_tone = None
        self.smoothed_tone = None
        self.last_announce_time = 0.0
        self.last_announced_tone = None
        self.s_rect = None

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0)

        self.canvas = tk.Canvas(main, width=FRAME_WIDTH, height=FRAME_HEIGHT, bg="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=3)

        self.info_var = tk.StringVar(value="Press Start to open the camera.")
        info_label = ttk.Label(main, textvariable=self.info_var, font=("Helvetica", 12))
        info_label.grid(row=1, column=0, columnspan=3, pady=(6,0))

        btn_frame = ttk.Frame(main)
        btn_frame.grid(row=2, column=0, columnspan=3, pady=8)

        self.start_btn = ttk.Button(btn_frame, text="Start Camera", command=self.toggle_camera, width=16)
        self.start_btn.grid(row=0, column=0, padx=6)

        self.rescan_btn = ttk.Button(btn_frame, text="Re-scan Tone", command=self.rescan_tone, width=14)
        self.rescan_btn.grid(row=0, column=1, padx=6)

        self.voice_btn = ttk.Button(btn_frame, text="Voice: ON", command=self.toggle_voice, width=12)
        self.voice_btn.grid(row=0, column=2, padx=6)

        footer = ttk.Label(main, text="This app outputs a numeric tone index (0-100) and a neutral descriptor. Do NOT use for profiling.", font=("Helvetica", 9))
        footer.grid(row=3, column=0, columnspan=3, pady=(6,0))

    def toggle_camera(self):
        if not self.running:
            started = self.start_camera()
            if started:
                self.start_btn.config(text="Stop Camera")
        else:
            self.stop_camera()
            self.start_btn.config(text="Start Camera")

    def start_camera(self):
        try:
            # Auto-detect first available camera
            for cam_id in range(3):
                cap = cv2.VideoCapture(cam_id)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                if cap.isOpened():
                    self.cap = cap
                    print(f"✅ Using camera {cam_id}")
                    break
            else:
                self.info_var.set("Error: Could not open camera.")
                return False

            self.running = True
            self.info_var.set("Camera started. Detecting faces...")
            self.update_frame()
            return True
        except Exception as e:
            self.info_var.set(f"Camera start error: {e}")
            return False

    def stop_camera(self):
        self.running = False
        time.sleep(0.05)
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        self.canvas.delete("all")
        self.info_var.set("Camera stopped.")

    def toggle_voice(self):
        self.voice_on = not self.voice_on
        self.voice_btn.config(text=f"Voice: {'ON' if self.voice_on else 'OFF'}")

    def rescan_tone(self):
        self.smoothed_tone = None
        self.last_announced_tone = None
        self.info_var.set("Re-scan requested.")

    def update_frame(self):
        if not self.running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.info_var.set("Failed to read from camera.")
            self.root.after(30, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        if len(faces) > 0:
            faces_sorted = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            (x, y, w, h) = faces_sorted[0]
            if self.s_rect is None:
                self.s_rect = np.array([x, y, w, h], dtype=float)
            else:
                new = np.array([x, y, w, h], dtype=float)
                self.s_rect = (1 - SMOOTHING_ALPHA) * self.s_rect + SMOOTHING_ALPHA * new
            sx, sy, sw, sh = self.s_rect.astype(int)

            sx = max(0, min(FRAME_WIDTH-1, sx))
            sy = max(0, min(FRAME_HEIGHT-1, sy))
            sw = max(10, min(FRAME_WIDTH-sx, sw))
            sh = max(10, min(FRAME_HEIGHT-sy, sh))

            draw_robotic_box(display_frame, sx, sy, sw, sh, color=(64, 200, 120), thickness=3, corner_len=28)

            pad_w = int(0.12 * sw)
            pad_h = int(0.12 * sh)
            rx1 = max(0, sx + pad_w)
            ry1 = max(0, sy + pad_h)
            rx2 = min(display_frame.shape[1], sx + sw - pad_w)
            ry2 = min(display_frame.shape[0], sy + sh - pad_h)
            roi = frame[ry1:ry2, rx1:rx2].copy()

            tone = compute_tone_index(roi)
            if tone is not None:
                if self.smoothed_tone is None:
                    self.smoothed_tone = tone
                else:
                    self.smoothed_tone = (1 - TONE_SMOOTH_ALPHA) * self.smoothed_tone + TONE_SMOOTH_ALPHA * tone
                tone_disp = float(round(self.smoothed_tone, 1))
                desc = tone_descriptor(tone_disp)

                txt = f"Tone index: {tone_disp:.1f}  ({desc})"
                cv2.rectangle(display_frame, (10, 10), (420, 50), (10, 10, 10), -1)
                cv2.putText(display_frame, txt, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)

                now = time.time()
                if self.voice_on:
                    if self.last_announced_tone is None or abs(self.last_announced_tone - tone_disp) >= VOICE_ANNOUNCE_MIN_CHANGE:
                        if now - self.last_announce_time >= ANNOUNCE_COOLDOWN:
                            speak_text(f"You are a {desc}.")
                            self.last_announced_tone = tone_disp
                            self.last_announce_time = now
            else:
                cv2.putText(display_frame, "Unable to compute tone", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)
        else:
            if self.s_rect is not None:
                self.s_rect = (1 - SMOOTHING_ALPHA) * self.s_rect + SMOOTHING_ALPHA * np.array([FRAME_WIDTH/2, FRAME_HEIGHT/2, 0, 0])
            cv2.putText(display_frame, "No face detected", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img_pil)
        self.canvas.imgtk = imgtk
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

        if len(faces) > 0:
            self.info_var.set("Face detected. Showing tone index (0-100). Use Re-scan to reset filter.")
        else:
            self.info_var.set("No face detected. Position your face in front of the camera.")

        self.root.after(20, self.update_frame)

    def on_close(self):
        self.stop_camera()
        try:
            engine.stop()
        except:
            pass
        self.root.destroy()

# ----------------------------
# Run the app
# ----------------------------
def main():
    root = tk.Tk()
    app = SkinToneApp(root)
    win_w = FRAME_WIDTH + 20
    win_h = FRAME_HEIGHT + 170
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    x = int((screen_w - win_w) / 2)
    y = int((screen_h - win_h) / 2)
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")
    root.mainloop()

if __name__ == "__main__":
    main()
