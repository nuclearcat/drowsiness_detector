#!/usr/bin/env python3
"""Real-time drowsiness detector using OpenCV face and eye cascades."""
import argparse
import math
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import shutil
import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Monitor a camera feed, infer whether eyes are open or closed, and "
            "emit a beep when eyes remain closed longer than the configured "
            "threshold."
        )
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index of the camera passed to cv2.VideoCapture (default: 0)",
    )
    parser.add_argument(
        "--sleep-threshold",
        type=float,
        default=15.0,
        help=(
            "Seconds eyes must stay closed before the alarm triggers (default: 15)."
        ),
    )
    parser.add_argument(
        "--eye-min-width-ratio",
        type=float,
        default=0.2,
        help=(
            "Minimum detected eye width as a fraction of the face width. "
            "Reduce when the detector misses smaller eyes (default: 0.2)."
        ),
    )
    parser.add_argument(
        "--eye-min-height-ratio",
        type=float,
        default=0.15,
        help=(
            "Minimum detected eye height as a fraction of the face height. "
            "Reduce when the detector misses smaller eyes (default: 0.15)."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show debug window with detection overlays.",
    )
    return parser.parse_args()


def load_cascade(name: str) -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / name
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Failed to load cascade model: {cascade_path}")
    return cascade


_BEEP_WAVE_PATH: Path | None = None


def _ensure_beep_wave() -> Path:
    """Create a cached WAV file containing a short tone for alarms."""
    global _BEEP_WAVE_PATH
    if _BEEP_WAVE_PATH is not None and _BEEP_WAVE_PATH.exists():
        return _BEEP_WAVE_PATH

    sample_rate = 44100
    duration = 0.5
    frequency = 2000.0
    samples = int(sample_rate * duration)

    with tempfile.NamedTemporaryFile(
        prefix="sleep_detector_", suffix=".wav", delete=False
    ) as tmp_file:
        with wave.open(tmp_file, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)

            frames = bytearray()
            for i in range(samples):
                angle = 2.0 * math.pi * frequency * (i / sample_rate)
                frames.extend(struct.pack("<h", int(32767 * math.sin(angle))))

            wav_file.writeframes(frames)

        _BEEP_WAVE_PATH = Path(tmp_file.name)

    return _BEEP_WAVE_PATH


def beep() -> None:
    """Emit an audible alert via the OS audio stack when possible."""
    try:
        import winsound  # type: ignore

        winsound.Beep(2000, 500)
        return
    except ImportError:
        pass

    players = (
        ("pw-play", []),
        ("paplay", []),
        ("aplay", ["-q"]),
    )

    tone_path: Path | None = None
    for player, extra_args in players:
        executable = shutil.which(player)
        if executable is None:
            continue
        try:
            if tone_path is None:
                tone_path = _ensure_beep_wave()
            subprocess.run(
                [executable, *extra_args, str(tone_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except (OSError, subprocess.SubprocessError):
            continue

    # ANSI BEL provides an audible alert in most terminals.
    sys.stdout.write("\a")
    sys.stdout.flush()


def main() -> int:
    args = parse_args()

    if args.sleep_threshold <= 0:
        print("--sleep-threshold must be positive", file=sys.stderr)
        return 2
    if args.eye_min_width_ratio <= 0 or args.eye_min_height_ratio <= 0:
        print("Eye size ratios must be positive", file=sys.stderr)
        return 2

    face_detector = load_cascade("haarcascade_frontalface_default.xml")
    eye_detector = load_cascade("haarcascade_eye_tree_eyeglasses.xml")

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Unable to open camera index {args.camera_index}", file=sys.stderr)
        return 1

    closed_start = None
    alarm_active = False
    last_beep_at = 0.0
    last_status = None
    last_status_print_ts = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera frame capture failed", file=sys.stderr)
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80),
            )

            eyes_open = False
            face_detected = len(faces) > 0
            face_roi = None

            if face_detected:
                # Focus on the largest face in the frame.
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                face_roi = (x, y, w, h)
                roi_gray = gray[y : y + h, x : x + w]
                eyes = eye_detector.detectMultiScale(
                    roi_gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(
                        max(1, int(w * args.eye_min_width_ratio)),
                        max(1, int(h * args.eye_min_height_ratio)),
                    ),
                )
                eyes_open = len(eyes) >= 1
            else:
                eyes = []

            now = time.time()
            if not face_detected:
                closed_start = None
                alarm_active = False
                status = "Face not detected"
            elif eyes_open:
                closed_start = None
                alarm_active = False
                status = "Eyes open"
            else:
                if closed_start is None:
                    closed_start = now
                closed_duration = now - closed_start
                alarm_active = closed_duration >= args.sleep_threshold
                status = f"Eyes closed ({closed_duration:0.1f}s)"

            if alarm_active:
                if (now - last_beep_at) >= 1.0:
                    beep()
                    last_beep_at = now
            else:
                last_beep_at = 0.0

            if status != last_status or (now - last_status_print_ts) > 1.0:
                print(status)
                last_status = status
                last_status_print_ts = now

            if args.debug:
                debug_frame = frame.copy()
                if face_roi is not None:
                    x, y, w, h = face_roi
                    cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(
                            debug_frame,
                            (x + ex, y + ey),
                            (x + ex + ew, y + ey + eh),
                            (255, 0, 0),
                            2,
                        )
                cv2.putText(
                    debug_frame,
                    status,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255) if "closed" in status.lower() else (0, 255, 0),
                    2,
                )
                cv2.imshow("Sleep Detector", debug_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if args.debug:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
