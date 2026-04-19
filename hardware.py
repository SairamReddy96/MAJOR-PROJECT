"""
Waste Classifier — Raspberry Pi 4 Model B
==========================================
Optimised specifically for Pi 4B:
  - pigpio  : hardware PWM servo (jitter-free on GPIO 12)
  - gpiozero: stepper + buzzer GPIO (clean, Pi 4 tested)
  - TFLite  : fast MobileNetV2 inference on ARM Cortex-A72

Hardware wiring (BCM pin numbering):
  Web Camera          → USB port  (index 1)
  Stepper driver IN1  → GPIO 8
  Stepper driver IN2  → GPIO 9
  Stepper driver IN3  → GPIO 10
  Stepper driver IN4  → GPIO 11
  Servo signal        → GPIO 12   ← hardware PWM pin on Pi 4
  Active Buzzer (+)   → GPIO 17   ← digital HIGH/LOW
  GND                 → any GND pin

Install dependencies:
  sudo apt install pigpio python3-pigpio -y
  sudo systemctl enable pigpiod && sudo systemctl start pigpiod
  pip install opencv-python tflite-runtime numpy gpiozero

Convert your model once (run on Pi or PC):
  pip install tensorflow
  python3 -c "
  import tensorflow as tf
  m = tf.keras.models.load_model('waste_classifier_efficientnetv2.keras')
  converter = tf.lite.TFLiteConverter.from_keras_model(m)
  tflite_model = converter.convert()
  open('waste_classifier.tflite', 'wb').write(tflite_model)
  print('Done')
  "

Run:
  python3 raspberry_pi4_waste_classifier.py
"""

import cv2
import time
import threading
import numpy as np
import pigpio
from gpiozero import OutputDevice

# ── Try TFLite first, fall back to full TensorFlow ────────────────────────────
try:
    import tflite_runtime.interpreter as tflite
    USE_TFLITE = True
    print("[Model] Using TFLite runtime (faster on Pi 4)")
except ImportError:
    import tensorflow as tf
    USE_TFLITE = False
    print("[Model] TFLite not found — falling back to TensorFlow")

# ── Pin map (BCM) ──────────────────────────────────────────────────────────────
STEPPER_PINS  = [8, 9, 10, 11]   # IN1-IN4 on ULN2003 / stepper driver
SERVO_PIN     = 12                # Hardware PWM — Pi 4 GPIO 12 (PWM0)
BUZZER_PIN    = 17                # Active buzzer — digital output

# ── Stepper config ─────────────────────────────────────────────────────────────
# Half-step sequence for 28BYJ-48 stepper motor
HALF_STEP_SEQ = [
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
]
STEP_DELAY    = 0.001             # seconds between steps
STEPS_240_DEG = 512               # 28BYJ-48: 4096 steps/rev → 512 ≈ 240°

# ── Servo config (pigpio pulse widths in microseconds) ─────────────────────────
SERVO_REST_US = 1500              # ~95°  (centre/rest)
SERVO_OPEN_US = 2400              # ~180° (fully open)
SERVO_FREQ    = 50                # Hz

# ── Model ──────────────────────────────────────────────────────────────────────
TFLITE_MODEL_PATH = 'waste_classifier.tflite'
KERAS_MODEL_PATH  = 'waste_classifier_efficientnetv2.keras'
CLASS_NAMES       = ["e-waste", "non-recyclable", "recyclable"]
INPUT_SIZE        = (224, 224)   # EfficientNetV2-S default input size

# ── HUD colors (BGR) ──────────────────────────────────────────────────────────
COLOR_MAP = {
    "e-waste":        (0, 0, 255),
    "non-recyclable": (0, 165, 255),
    "recyclable":     (0, 255, 0),
}

# ══════════════════════════════════════════════════════════════════════════════
# Model loader
# ══════════════════════════════════════════════════════════════════════════════
def load_model():
    if USE_TFLITE:
        interp = tflite.Interpreter(model_path=TFLITE_MODEL_PATH)
        interp.allocate_tensors()
        return interp
    else:
        return tf.keras.models.load_model(KERAS_MODEL_PATH)

def classify_frame(frame: np.ndarray, model) -> tuple[str, float]:
    img = cv2.resize(frame, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # EfficientNetV2 expects RGB
    img = img.astype(np.float32)
    # EfficientNetV2 preprocessing: scales pixels to [-1, 1]
    img = (img - 127.5) / 127.5
    img = np.expand_dims(img, axis=0)

    if USE_TFLITE:
        inp = model.get_input_details()[0]
        out = model.get_output_details()[0]
        model.set_tensor(inp['index'], img)
        model.invoke()
        preds = model.get_tensor(out['index'])[0]
    else:
        preds = model.predict(img, verbose=0)[0]

    idx        = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(preds[idx])

# ══════════════════════════════════════════════════════════════════════════════
# GPIO — Stepper (gpiozero OutputDevice, no root needed)
# ══════════════════════════════════════════════════════════════════════════════
class StepperMotor:
    def __init__(self, pins: list[int]):
        self.coils = [OutputDevice(p, active_high=True, initial_value=False)
                      for p in pins]

    def _set_step(self, step_idx: int):
        for coil, val in zip(self.coils, HALF_STEP_SEQ[step_idx % 8]):
            coil.value = val

    def _off(self):
        for coil in self.coils:
            coil.off()

    def rotate(self, steps: int, clockwise: bool = True):
        seq = range(8) if clockwise else range(7, -1, -1)
        for _ in range(steps):
            for s in seq:
                self._set_step(s)
                time.sleep(STEP_DELAY)
        self._off()

    def close(self):
        self._off()
        for coil in self.coils:
            coil.close()

# ══════════════════════════════════════════════════════════════════════════════
# GPIO — Servo (pigpio hardware PWM — jitter-free on Pi 4)
# ══════════════════════════════════════════════════════════════════════════════
class ServoController:
    def __init__(self, pi: pigpio.pi, pin: int):
        self.pi  = pi
        self.pin = pin
        self.pi.set_mode(pin, pigpio.OUTPUT)
        self.set_angle(SERVO_REST_US)

    def set_angle(self, pulse_width_us: int):
        self.pi.set_servo_pulsewidth(self.pin, pulse_width_us)

    def open(self):
        self.set_angle(SERVO_OPEN_US)
        time.sleep(2.0)

    def close(self):
        self.set_angle(SERVO_REST_US)
        time.sleep(1.0)

    def open_and_close(self):
        self.open()
        self.close()

    def stop(self):
        self.pi.set_servo_pulsewidth(self.pin, 0)   # disable PWM signal

# ══════════════════════════════════════════════════════════════════════════════
# GPIO — Buzzer
# ══════════════════════════════════════════════════════════════════════════════
class Buzzer:
    def __init__(self, pin: int):
        self._dev = OutputDevice(pin, active_high=True, initial_value=False)

    def beep(self, duration: float = 0.5):
        def _beep():
            self._dev.on()
            time.sleep(duration)
            self._dev.off()
        threading.Thread(target=_beep, daemon=True).start()

    def close(self):
        self._dev.off()
        self._dev.close()

# ══════════════════════════════════════════════════════════════════════════════
# Sort actions
# ══════════════════════════════════════════════════════════════════════════════
def sort_recyclable(motor: StepperMotor, servo: ServoController, buzzer: Buzzer):
    print("[Sort] Recyclable → CW to bin 1")
    buzzer.beep(0.5)
    motor.rotate(STEPS_240_DEG, clockwise=True)
    time.sleep(0.3)
    servo.open_and_close()
    motor.rotate(STEPS_240_DEG, clockwise=False)

def sort_ewaste(motor: StepperMotor, servo: ServoController, buzzer: Buzzer):
    print("[Sort] E-waste → CCW to bin 2")
    buzzer.beep(1.0)
    motor.rotate(STEPS_240_DEG, clockwise=False)
    time.sleep(0.3)
    servo.open_and_close()
    motor.rotate(STEPS_240_DEG, clockwise=True)

def sort_non_recyclable(servo: ServoController, buzzer: Buzzer):
    print("[Sort] Non-recyclable → open in-place")
    buzzer.beep(0.5)
    time.sleep(0.3)
    servo.open_and_close()

# ══════════════════════════════════════════════════════════════════════════════
# Motion detector (replaces IR sensor)
# ══════════════════════════════════════════════════════════════════════════════
class MotionDetector:
    """
    Detects when a new object is placed in front of the webcam using
    frame-differencing. Triggers once after `settle_frames` consecutive
    frames with motion, then resets — preventing repeat triggers.
    """
    def __init__(self, threshold: float = 15.0, settle_frames: int = 8):
        self.threshold     = threshold
        self.settle_frames = settle_frames
        self._prev_gray    = None
        self._count        = 0
        self._triggered    = False

    def update(self, frame: np.ndarray) -> bool:
        gray = cv2.GaussianBlur(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (15, 15), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return False

        score = float(np.mean(cv2.absdiff(self._prev_gray, gray)))
        self._prev_gray = gray

        if score > self.threshold:
            self._count += 1
            self._triggered = False
        else:
            if self._count >= self.settle_frames and not self._triggered:
                self._triggered = True
                self._count = 0
                return True          # ← fire exactly once per object placement
            self._count = 0

        return False

# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Model ─────────────────────────────────────────────────────────────────
    print("[System] Loading EfficientNetV2 model...")
    model = load_model()
    print("[System] Model ready.")

    # ── pigpio daemon (must be running: sudo systemctl start pigpiod) ─────────
    pi = pigpio.pi()
    if not pi.connected:
        raise RuntimeError(
            "pigpiod not running. Start it with: sudo systemctl start pigpiod")

    # ── Hardware init ─────────────────────────────────────────────────────────
    motor  = StepperMotor(STEPPER_PINS)
    servo  = ServoController(pi, SERVO_PIN)
    buzzer = Buzzer(BUZZER_PIN)

    # Home servo
    servo.close()

    # ── Camera ────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("[Camera] Error: could not open webcam.")
        servo.stop(); motor.close(); buzzer.close(); pi.stop()
        return

    # Pi 4 can handle 1080p; set 720p for balanced preview + speed
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detector           = MotionDetector(threshold=15.0, settle_frames=8)
    current_label      = "recyclable"
    current_confidence = 0.0
    last_classify_time = 0.0
    CLASSIFY_INTERVAL  = 0.4          # Pi 4 is fast enough for 2.5 fps inference
    sort_lock          = threading.Lock()

    print("[System] Running — press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Camera] Frame read error.")
                break

            # ── Classify at intervals ──────────────────────────────────────
            now = time.time()
            if now - last_classify_time >= CLASSIFY_INTERVAL:
                current_label, current_confidence = classify_frame(frame, model)
                last_classify_time = now

            # ── Object detection ──────────────────────────────────────────
            if detector.update(frame) and sort_lock.acquire(blocking=False):
                label_snap = current_label

                def _sort():
                    try:
                        if label_snap == "recyclable":
                            sort_recyclable(motor, servo, buzzer)
                        elif label_snap == "e-waste":
                            sort_ewaste(motor, servo, buzzer)
                        else:
                            sort_non_recyclable(servo, buzzer)
                    finally:
                        sort_lock.release()

                threading.Thread(target=_sort, daemon=True).start()

            # ── HUD ───────────────────────────────────────────────────────
            color  = COLOR_MAP.get(current_label, (255, 255, 255))
            status = "SORTING..." if sort_lock.locked() else "Ready"

            cv2.putText(frame, f"Label : {current_label}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Conf  : {current_confidence:.1%}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Status: {status}",
                        (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(frame, "Press Q to quit",
                        (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow('Waste Classifier — Pi 4', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        servo.stop()
        motor.close()
        buzzer.close()
        pi.stop()
        print("[System] Shutdown complete.")

if __name__ == "__main__":
    main()
