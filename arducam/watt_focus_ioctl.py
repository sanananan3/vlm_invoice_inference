#!/usr/bin/env python3
"""
Distance-based polynomial focus for Arducam B0478 (IMX586, USB3 UVC) on Jetson.

Algorithm (from watt_ocr_node.py):
  - box_height received from ROS2 topic /box_height_node/box_height (Float32, meters)
  - Focus value computed from a 6th-degree polynomial fit over cam_distance - box_height.
  - Focus applied via direct VIDIOC_S_CTRL ioctl: ~0.3 ms  (vs 5.6 ms for v4l2-ctl).

Keys in preview:
    v       = measure sharpness at current focus (Laplacian variance)
    s       = save full-res still
    +/-     = nudge focus ±8
    q       = quit
"""

import argparse
import os
import fcntl
import ctypes
import time
import sys
import threading
from datetime import datetime
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

DEVICE    = "/dev/video8"
FOCUS_MIN = 0
FOCUS_MAX = 1023

V4L2_CID_FOCUS_ABSOLUTE = 0x009a090a
VIDIOC_S_CTRL           = 0xc008561c  # _IOWR('V', 28, struct v4l2_control)

# Polynomial coefficients (from watt_ocr_node.py set_manual_focus)
_P = [
    21.2608470,
    -1.91517310,
     0.0545538752,
    -0.000736795825,
     0.00000481800679,
    -0.0000000122892285,
]
_P_BIAS = 482.9817158896908
_P_OFFSET = 40  # empirical correction added after polynomial


class v4l2_control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


class Focuser:
    """Holds a raw fd to issue focus ioctls cheaply."""
    def __init__(self, device=DEVICE):
        self.fd   = os.open(device, os.O_RDWR)
        self.last = None

    def set(self, value):
        value = max(FOCUS_MIN, min(FOCUS_MAX, int(value)))
        c = v4l2_control(V4L2_CID_FOCUS_ABSOLUTE, value)
        fcntl.ioctl(self.fd, VIDIOC_S_CTRL, c)
        self.last = value
        return value

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def poly_focus(cam_distance_m: float, box_height_m: float) -> tuple[int, float]:
    """
    Compute the focus absolute value from camera and box heights (meters).

    Returns (focus_value, distance_cm).
    """
    distance_cm = (cam_distance_m - box_height_m) * 100.0
    val = _P_BIAS
    for i, coef in enumerate(_P, start=1):
        val += coef * (distance_cm ** i)
    focus_value = int(val) + _P_OFFSET
    focus_value = max(FOCUS_MIN, min(FOCUS_MAX, focus_value))
    return focus_value, distance_cm


def apply_poly_focus(foc: Focuser, cam_distance_m: float, box_height_m: float) -> dict:
    """
    Compute focus via polynomial, apply via ioctl.
    Returns a timing/result dict.
    """
    t_poly_s = time.perf_counter()
    focus_val, distance_cm = poly_focus(cam_distance_m, box_height_m)
    t_poly   = time.perf_counter() - t_poly_s

    t_ioctl_s = time.perf_counter()
    foc.set(focus_val)
    t_ioctl   = time.perf_counter() - t_ioctl_s

    return {
        "focus_val"   : focus_val,
        "distance_cm" : distance_cm,
        "t_poly_ms"   : t_poly  * 1000,
        "t_ioctl_ms"  : t_ioctl * 1000,
        "t_total_ms"  : (t_poly + t_ioctl) * 1000,
    }


# ---------------------------------------------------------------------------
# Sharpness measurement (optional verification)
# ---------------------------------------------------------------------------

def sharpness(gray: np.ndarray) -> float:
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def measure_sharpness(cap, roi_frac: float = 0.5) -> tuple[float, float]:
    """Read one frame and return (sharpness, elapsed_ms)."""
    t = time.perf_counter()
    ok, frame = cap.read()
    if not ok:
        return 0.0, (time.perf_counter() - t) * 1000
    h, w = frame.shape[:2]
    cw, ch = int(w * roi_frac), int(h * roi_frac)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    gray = cv2.cvtColor(frame[y0:y0 + ch, x0:x0 + cw], cv2.COLOR_BGR2GRAY)
    s = sharpness(gray)
    return s, (time.perf_counter() - t) * 1000


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def open_cap(device: str, w: int, h: int, fps: int):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS,         fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    return cap


def capture_still(device: str, foc: Focuser, focus_val: int,
                  cap_w: int, cap_h: int, cap_fps: int,
                  outdir: str, fmt: str, flush: int = 4):
    t0 = time.perf_counter()
    cap = open_cap(device, cap_w, cap_h, cap_fps)
    if not cap.isOpened():
        print("[!] capture open failed", file=sys.stderr)
        return None
    foc.set(focus_val)
    frame = None
    for _ in range(flush):
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return None
    cap.release()
    h, w = frame.shape[:2]
    os.makedirs(outdir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(outdir, f"capture_{w}x{h}_{ts}.{fmt}")
    if fmt.lower() in ("jpg", "jpeg"):
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(path, frame)
    print(f"[+] Saved {path} ({w}x{h})  {(time.perf_counter()-t0)*1000:.0f} ms")
    return path


# ---------------------------------------------------------------------------
# ROS2 subscriber (runs in background thread)
# ---------------------------------------------------------------------------

class BoxHeightSubscriber(Node):
    def __init__(self, topic: str):
        super().__init__('watt_focus_ioctl')
        self._lock      = threading.Lock()
        self._box_height = None
        self._updated   = False
        self.create_subscription(Float32, topic, self._cb, 10)
        self.get_logger().info(f'Subscribing to [{topic}]')

    def _cb(self, msg: Float32):
        with self._lock:
            self._box_height = msg.data
            self._updated    = True

    def pop_update(self):
        """Returns (box_height, updated). Clears the updated flag."""
        with self._lock:
            val     = self._box_height
            updated = self._updated
            self._updated = False
        return val, updated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Distance-based polynomial focus (watt_ocr algorithm) via ioctl"
    )
    ap.add_argument("--device",            default=DEVICE)
    ap.add_argument("--cam-distance",      type=float, required=True,
                    help="Camera height from ground (meters)")
    ap.add_argument("--box-height-topic",  default="/box_height_node/box_height",
                    help="ROS2 topic for box_height (std_msgs/Float32)")
    ap.add_argument("--preview-width",     type=int, default=1280)
    ap.add_argument("--preview-height",    type=int, default=720)
    ap.add_argument("--preview-fps",       type=int, default=120)
    ap.add_argument("--capture-width",     type=int, default=3840)
    ap.add_argument("--capture-height",    type=int, default=2160)
    ap.add_argument("--capture-fps",       type=int, default=20)
    ap.add_argument("--outdir",            default="captures")
    ap.add_argument("--format",            default="jpg", choices=["jpg", "jpeg", "png"])
    ap.add_argument("--no-preview",        action="store_true")
    args = ap.parse_args()

    # ROS2 init + spin in background thread
    rclpy.init()
    ros_node = BoxHeightSubscriber(args.box_height_topic)
    ros_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    ros_thread.start()

    foc = Focuser(args.device)
    cap = open_cap(args.device, args.preview_width, args.preview_height, args.preview_fps)
    if not cap.isOpened():
        print(f"[!] cannot open {args.device}", file=sys.stderr)
        sys.exit(1)
    print(f"[*] Poly-focus @ {int(cap.get(3))}x{int(cap.get(4))}")
    print(f"[*] Waiting for box_height on [{args.box_height_topic}] ...")
    print("[*] Keys: v=sharpness  s=save  +/-=nudge  q=quit")

    cam_distance = args.cam_distance
    box_height   = None
    focus_val    = FOCUS_MIN
    last_msg     = ""
    last_msg_t   = 0.0
    last_sharp   = None

    while True:
        # ROS2에서 새 box_height 도착하면 자동 포커스
        new_bh, updated = ros_node.pop_update()
        if updated and new_bh is not None:
            box_height = new_bh
            result     = apply_poly_focus(foc, cam_distance, box_height)
            focus_val  = result["focus_val"]
            last_msg   = (f"AUTO focus={focus_val}  "
                          f"box={box_height*100:.1f}cm  "
                          f"dist={result['distance_cm']:.1f}cm  "
                          f"{result['t_total_ms']:.1f}ms")
            last_msg_t = time.time()
            print(f"[PF] {last_msg}")

        if args.no_preview:
            time.sleep(0.05)
            continue

        ok, frame = cap.read()
        if not ok:
            break

        disp = cv2.resize(frame, (1280, 720))

        # HUD
        cv2.putText(disp, f"focus={focus_val}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        if box_height is not None:
            cv2.putText(disp,
                        f"cam={cam_distance*100:.1f}cm  box={box_height*100:.1f}cm  "
                        f"dist={(cam_distance-box_height)*100:.1f}cm",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        else:
            cv2.putText(disp, "Waiting for box_height...",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
        if last_sharp is not None:
            cv2.putText(disp, f"sharpness={last_sharp:.1f}",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
        cv2.putText(disp, "v=sharpness  s=save  +/-=nudge  q=quit",
                    (20, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        if last_msg and time.time() - last_msg_t < 2.5:
            cv2.putText(disp, last_msg,
                        (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.imshow("Watt Poly-Focus - ioctl", disp)

        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break

        elif k == ord("v"):
            s, ms      = measure_sharpness(cap)
            last_sharp = s
            last_msg   = f"sharpness={s:.1f}  ({ms:.1f} ms)"
            last_msg_t = time.time()
            print(f"[V]  sharpness={s:.1f}  read={ms:.1f} ms")

        elif k == ord("s"):
            cap.release()
            p = capture_still(args.device, foc, focus_val,
                              args.capture_width, args.capture_height,
                              args.capture_fps, args.outdir, args.format)
            cap = open_cap(args.device, args.preview_width,
                           args.preview_height, args.preview_fps)
            foc.set(focus_val)
            last_msg   = f"Saved: {os.path.basename(p)}" if p else "Capture failed!"
            last_msg_t = time.time()

        elif k in (ord("+"), ord("=")):
            focus_val  = foc.set(focus_val + 8)
            last_msg   = f"nudge → focus={focus_val}"
            last_msg_t = time.time()

        elif k in (ord("-"), ord("_")):
            focus_val  = foc.set(focus_val - 8)
            last_msg   = f"nudge → focus={focus_val}"
            last_msg_t = time.time()

    cap.release()
    foc.close()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
