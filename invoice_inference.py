#!/usr/bin/env python3
"""
Arducam IMX586 → Poly-focus → YOLO invoice crop → InternVL TRT-LLM OCR

Pipeline:
  1. /dev/video8 (Arducam B0478) opens at preview resolution
  2. ROS2 /box_height_node/box_height → polynomial focus ioctl (auto)
  3. space/s keypress → capture frame → YOLO engine crop → InternVL inference

Run inside the TensorRT-LLM container where tensorrt, tensorrt_llm,
ultralytics are installed.  ROS2 is optional (focus stays fixed if absent).

Keys:
  space / s   capture current frame → YOLO crop → InternVL OCR
  v           Laplacian sharpness of current frame
  +/-         nudge focus ±8
  q           quit
"""

import argparse
import fcntl
import ctypes
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
_WORKSPACE    = Path("/workspace")
_TRTLLM_DIR   = _WORKSPACE / "trtllm"
_VLM_ROOT     = _WORKSPACE

DEVICE    = "/dev/video0"
FOCUS_MIN = 0
FOCUS_MAX = 1023

V4L2_CID_FOCUS_ABSOLUTE = 0x009a090a
VIDIOC_S_CTRL           = 0xc008561c

_P = [
    21.2608470,
    -1.91517310,
     0.0545538752,
    -0.000736795825,
     0.00000481800679,
    -0.0000000122892285,
]
_P_BIAS   = 482.9817158896908
_P_OFFSET = 40


# ── V4L2 focus ─────────────────────────────────────────────────────────────

class v4l2_control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


class Focuser:
    def __init__(self, device=DEVICE):
        self.fd   = os.open(device, os.O_RDWR)
        self.last = None

    def set(self, value):
        value = max(FOCUS_MIN, min(FOCUS_MAX, int(value)))
        fcntl.ioctl(self.fd, VIDIOC_S_CTRL, v4l2_control(V4L2_CID_FOCUS_ABSOLUTE, value))
        self.last = value
        return value

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


def poly_focus(cam_m: float, box_m: float):
    d = (cam_m - box_m) * 100.0
    val = _P_BIAS
    for i, c in enumerate(_P, 1):
        val += c * d ** i
    return max(FOCUS_MIN, min(FOCUS_MAX, int(val) + _P_OFFSET)), d


# ── ROS2 box_height subscriber (optional) ──────────────────────────────────

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False


class BoxHeightSubscriber:
    """Thin wrapper — real ROS2 node or no-op stub depending on availability."""

    def __init__(self, topic: str):
        self._lock    = threading.Lock()
        self._val     = None
        self._updated = False
        if _HAS_ROS:
            rclpy.init()
            self._node = _BoxHeightNode(topic, self._lock,
                                        lambda v: self._set(v))
            threading.Thread(target=rclpy.spin,
                             args=(self._node,), daemon=True).start()
        else:
            print("[WARN] rclpy not found — box_height auto-focus disabled")

    def _set(self, v):
        with self._lock:
            self._val     = v
            self._updated = True

    def pop(self):
        with self._lock:
            v, u          = self._val, self._updated
            self._updated = False
        return v, u

    def shutdown(self):
        if _HAS_ROS:
            rclpy.shutdown()


if _HAS_ROS:
    class _BoxHeightNode(Node):
        def __init__(self, topic, lock, setter):
            super().__init__("watt_invoice_pipeline")
            self._setter = setter
            self.create_subscription(Float32, topic, self._cb, 10)
            self.get_logger().info(f"Subscribing [{topic}]")

        def _cb(self, msg):
            self._setter(msg.data)


# ── YOLO invoice detector ───────────────────────────────────────────────────

class InvoiceDetector:
    """
    Wraps a YOLO TRT engine (.engine) via ultralytics.
    Falls back to the .pt file if the engine can't be loaded.
    """

    def __init__(self, engine_path: str, pt_fallback: str = None, conf: float = 0.3):
        from ultralytics import YOLO
        try:
            self.model = YOLO(engine_path, task='obb')
            print(f"[YOLO] loaded engine: {engine_path}")
        except Exception as e:
            if pt_fallback and Path(pt_fallback).exists():
                print(f"[YOLO] engine load failed ({e}), falling back to {pt_fallback}")
                self.model = YOLO(pt_fallback, task='obb')
            else:
                raise
        self.conf = conf

    def crop_best(self, frame_bgr: np.ndarray):
        """
        Returns (crop_bgr, box_xyxy) where box_xyxy=(x1,y1,x2,y2).
        If no invoice detected, returns (frame_bgr, None).
        """
        results = self.model(frame_bgr, conf=self.conf, verbose=False)
        boxes   = results[0].obb
        if boxes is None or len(boxes) == 0:
            return frame_bgr, None
        idx        = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy().astype(int)
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return frame_bgr, None
        return frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


# ── InternVL TRT-LLM inference ──────────────────────────────────────────────

class InternVLRunner:
    """
    Loads InternVL vision encoder (PyTorch) + LLM (TRT-LLM) once,
    then runs inference on BGR numpy frames via run_one_ndarray().
    """

    def __init__(
        self,
        model_id: str,
        engine_dir: str,
        visual_engine_path: str = None,
        dtype_str: str = "float16",
        input_size: int = 448,
        device: str = "cuda",
        kv_cache_fraction: float = 0.3,
    ):
        import gc
        import torch
        from transformers import AutoModel, AutoTokenizer

        for p in (_TRTLLM_DIR, _VLM_ROOT):
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)

        import internvl_static_trtllm_profile as _ivp
        import intern_profile as _base

        self._ivp    = _ivp
        self._base   = _base
        self.device  = device
        self.dtype   = torch.float16 if dtype_str == "float16" else torch.bfloat16
        self.input_size = input_size

        print(f"[VLM] loading PyTorch InternVL: {model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            model_id, torch_dtype=self.dtype, low_cpu_mem_usage=True,
            trust_remote_code=True, use_flash_attn=False,
        ).eval()
        _base.configure_image_token_count(self.model, input_size)
        llm_vocab_size = _ivp.get_llm_vocab_size(self.model)
        if hasattr(self.model, "language_model"):
            del self.model.language_model
            gc.collect()
        self.model = self.model.to(device)
        self.model.llm_vocab_size_for_trt = llm_vocab_size

        print(f"[VLM] loading TRT-LLM engine: {engine_dir}")
        Runner = _ivp.get_runner_class()
        try:
            self.runner = Runner.from_dir(
                engine_dir=engine_dir, rank=0,
                kv_cache_free_gpu_memory_fraction=kv_cache_fraction,
            )
        except TypeError:
            self.runner = Runner.from_dir(engine_dir=engine_dir, rank=0)

        self.visual_engine = None
        if visual_engine_path:
            print(f"[VLM] loading TRT visual engine: {visual_engine_path}")
            self.visual_engine = _ivp.VisualTRTEngine(visual_engine_path, device=device)

        print("[VLM] ready")

    def infer(
        self,
        frame_bgr: np.ndarray,
        task: str = "invoice_unit",
        output_mode: str = "compact",
        max_new_tokens: int = 48,
        prompt: str = None,
    ):
        if prompt is None:
            if task == "receipt_total":
                prompt = self._ivp.RECEIPT_TOTAL_PROMPT
            else:
                prompt = self._base.PROMPTS[output_mode]

        pred, raw, ok, timing = self._ivp.run_one_ndarray(
            self.model, self.tokenizer, self.runner,
            frame_bgr,
            device=self.device,
            dtype=self.dtype,
            max_new_tokens=max_new_tokens,
            input_size=self.input_size,
            output_mode=output_mode,
            prompt=prompt,
            task=task,
            visual_engine=self.visual_engine,
        )
        return pred, raw, ok, timing


# ── Camera helpers ──────────────────────────────────────────────────────────

def open_cap(device: str, w: int, h: int, fps: int):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS,         fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    return cap


# ── Main loop ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Camera → YOLO crop → InternVL TRT-LLM invoice OCR"
    )
    # camera
    ap.add_argument("--device",            default=DEVICE)
    ap.add_argument("--cam-distance",      type=float, required=True,
                    help="Camera height above ground (meters)")
    ap.add_argument("--box-height-topic",  default="/box_height_node/box_height")
    ap.add_argument("--preview-width",     type=int, default=1280)
    ap.add_argument("--preview-height",    type=int, default=720)
    ap.add_argument("--preview-fps",       type=int, default=120)
    # YOLO
    ap.add_argument("--yolo-engine",
                    default=str(_WORKSPACE / "arducam/yolo/yolo26n_invoice_detect.engine"))
    ap.add_argument("--yolo-pt",
                    default=str(_WORKSPACE / "arducam/yolo/yolo26n_invoice_detect.pt"))
    ap.add_argument("--yolo-conf",         type=float, default=0.3)
    # InternVL
    ap.add_argument("--model-id",          default="/workspace/models/internvl3-2b-invoice-merged")
    ap.add_argument("--engine-dir",
                    default="/workspace/trtllm_out_calib_64/internvl3_2b_lora_finetuned/trt_engine_w8a8_sq")
    ap.add_argument("--visual-engine",     default="/workspace/trtllm_out_calib_64/internvl3_2b_lora_finetuned/visual_fp16/visual_encoder_fp16.plan")
    ap.add_argument("--task",              default="invoice_unit",
                    choices=["invoice_unit", "receipt_total"])
    ap.add_argument("--output-mode",       default="compact",
                    choices=["compact", "json", "full"])
    ap.add_argument("--max-new-tokens",    type=int, default=48)
    ap.add_argument("--kv-cache-fraction", type=float, default=0.3)
    # misc
    ap.add_argument("--outdir",            default=str(_WORKSPACE / "captures"))
    ap.add_argument("--no-preview",        action="store_true")
    args = ap.parse_args()

    # ── Load models ─────────────────────────────────────────────────────────
    detector = InvoiceDetector(
        engine_path=args.yolo_engine,
        pt_fallback=args.yolo_pt,
        conf=args.yolo_conf,
    )
    vlm = InternVLRunner(
        model_id=args.model_id,
        engine_dir=args.engine_dir,
        visual_engine_path=args.visual_engine,
        device="cuda",
        kv_cache_fraction=args.kv_cache_fraction,
    )

    # ── ROS2 + camera ───────────────────────────────────────────────────────
    ros = BoxHeightSubscriber(args.box_height_topic)
    cap = open_cap(args.device, args.preview_width, args.preview_height,
                args.preview_fps)
    if not cap.isOpened():
        print(f"[!] cannot open {args.device}", file=sys.stderr)
        sys.exit(1)
    foc = Focuser(args.device)

    cam_distance = args.cam_distance
    box_height   = None
    focus_val    = FOCUS_MIN
    last_msg     = ""
    last_msg_t   = 0.0
    last_pred    = None

    print(f"[*] Camera {int(cap.get(3))}x{int(cap.get(4))} @ {int(cap.get(5))} fps")
    print("[*] Keys: space/s=infer  v=sharpness  +/-=nudge  q=quit")

    while True:
        # ── auto-focus from ROS2 box_height ─────────────────────────────────
        new_bh, updated = ros.pop()
        if updated and new_bh is not None:
            box_height     = new_bh
            focus_val, dcm = poly_focus(cam_distance, box_height)
            foc.set(focus_val)
            print(f"[PF] box={box_height*100:.1f}cm  dist={dcm:.1f}cm  focus={focus_val}")

        ok, frame = cap.read()
        if not ok:
            break

        # ── preview ─────────────────────────────────────────────────────────
        if not args.no_preview:
            disp = cv2.resize(frame, (1280, 720))
            cv2.putText(disp, f"focus={focus_val}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            bh_str = f"{box_height*100:.1f}cm" if box_height is not None else "—"
            cv2.putText(disp,
                        f"cam={cam_distance*100:.1f}cm  box={bh_str}",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
            if last_pred is not None:
                cv2.putText(disp, str(last_pred)[:80],
                            (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            if last_msg and time.time() - last_msg_t < 3.0:
                cv2.putText(disp, last_msg,
                            (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            cv2.putText(disp, "space/s=infer  v=sharp  +/-=nudge  q=quit",
                        (20, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("Invoice Pipeline", disp)

        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break

        elif k in (ord("s"), ord(" ")):
            t0 = time.perf_counter()

            # YOLO crop
            crop, box = detector.crop_best(frame)
            t_yolo = (time.perf_counter() - t0) * 1000
            if box is None:
                print(f"[YOLO] no detection — full frame  ({t_yolo:.1f} ms)")
            else:
                x1, y1, x2, y2 = box
                print(f"[YOLO] ({x1},{y1})-({x2},{y2})  {t_yolo:.1f} ms")

            # InternVL inference
            pred, raw, parse_ok, timing = vlm.infer(
                crop,
                task=args.task,
                output_mode=args.output_mode,
                max_new_tokens=args.max_new_tokens,
            )
            t_total = (time.perf_counter() - t0) * 1000

            last_pred  = pred
            last_msg   = f"OCR {timing['trt_llm_ms']:.0f}ms | {raw[:50]}"
            last_msg_t = time.time()

            print(f"[PRED]   {pred}")
            print(f"[RAW]    {raw}")
            print(
                f"[TIMING] yolo={t_yolo:.1f}ms  "
                f"vit={timing.get('vit_ms', 0):.1f}ms  "
                f"llm={timing['trt_llm_ms']:.1f}ms  "
                f"total={t_total:.1f}ms"
            )

            # save crop for debugging
            os.makedirs(args.outdir, exist_ok=True)
            ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
            crop_path = os.path.join(args.outdir, f"crop_{ts}.jpg")
            cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"[+] crop → {crop_path}")

        elif k == ord("v"):
            ok2, frm = cap.read()
            if ok2:
                h, w    = frm.shape[:2]
                cw, ch  = w // 2, h // 2
                roi     = frm[(h - ch) // 2:(h + ch) // 2,
                              (w - cw) // 2:(w + cw) // 2]
                gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                s       = cv2.Laplacian(gray, cv2.CV_64F).var()
                last_msg   = f"sharpness={s:.1f}"
                last_msg_t = time.time()
                print(f"[V] sharpness={s:.1f}")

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
    ros.shutdown()


if __name__ == "__main__":
    main()
