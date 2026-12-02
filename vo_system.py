"""
vo_system.py  -  Reliability-Aware Indoor Monocular Visual Odometry (single file)
=================================================================================
Merged from: visual_odometry.py + live_camera.py + run_live.py

Contents
--------
  Camera / calibration      : TUM file, preset, manual K, FOV estimate
  Frame sources             : ImageFolderSource, VideoSource,
                              LiveWebcamSource, IPCameraSource
  CalibrationHelper         : interactive checkerboard calibration
  Tracker                   : FAST + Lucas-Kanade optical flow
  PoseEstimator             : Essential matrix -> recoverPose, triangulated scale
  ConfidenceMapper [NOVEL 1]: reprojection error -> green/yellow/red + EMA score
  MotionHeatmap    [NOVEL 2]: XZ occupancy / velocity heatmap
  VOPipeline, Visualizer, save_plot, run()
  CLI                       : one entry point for datasets, videos, webcam, phone

Usage
-----
  # Dataset (TUM image folder)
  python vo_system.py --images rgbd_dataset_freiburg1_desk/rgb --calib fr1 --skip 2
  python vo_system.py --images dataset/seq/images --calib_file camera.txt
  python vo_system.py --images ... --calib fr1 --no_preview      # headless, PNG only

  # Video file
  python vo_system.py --video my_video.mp4 --calib fr1 --skip 2

  # Laptop webcam (FOV-estimated intrinsics)
  python vo_system.py --source webcam

  # Calibrate with a checkerboard first, then run
  python vo_system.py --source webcam --calibrate
  python vo_system.py --source webcam --calib_file live_cam.txt

  # Phone camera over Wi-Fi (IP Webcam on Android)
  python vo_system.py --source phone --phone_ip 192.168.1.42 --phone_port 8080
"""

import argparse
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Constants / tuning knobs
# ─────────────────────────────────────────────────────────────────────────────
MIN_TRACKED_PTS   = 200
MAX_TRACKED_PTS   = 600
MAX_DETECT_PTS    = 800
DEPTH_NEAR        = 0.1
DEPTH_FAR         = 200.0
MAX_REPROJ_PX     = 2.0
MIN_SCALE         = 0.05
MAX_SCALE         = 20.0
MAX_CLOUD_PTS     = 6000
MAX_TRAJ_PTS      = 3000
DISPLAY_EVERY     = 3
STATS_EVERY       = 10

# Novel 1: confidence thresholds (pixels)
LOW_REPROJ        = 0.8    # below -> green
HIGH_REPROJ       = 1.6    # above -> red
CONF_SMOOTH       = 0.05   # EMA smoothing factor for running confidence

# Novel 2: heatmap grid
HEATMAP_CELLS     = 64
HEATMAP_WIN_PX    = 600
HEATMAP_BLUR_K    = 9

PRESETS = {
    "fr1": np.array([
        [517.306,   0.,      318.643],
        [  0.,    516.469,  255.314],
        [  0.,      0.,       1.   ],
    ]),
    "fr2": np.array([
        [520.908,   0.,      325.141],
        [  0.,    521.007,  249.701],
        [  0.,      0.,       1.   ],
    ]),
    "fr3": np.array([
        [535.433,   0.,      320.106],
        [  0.,    539.215,  247.630],
        [  0.,      0.,       1.   ],
    ]),
}

LK_PARAMS = dict(
    winSize         = (21, 21),
    maxLevel        = 3,
    criteria        = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01),
    minEigThreshold = 1e-4,
)


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Pose:
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def position(self) -> np.ndarray:
        return self.t.copy()


@dataclass
class FramePair:
    img_prev:  np.ndarray
    img_curr:  np.ndarray
    pts_prev:  np.ndarray   # (N,2)
    pts_curr:  np.ndarray   # (N,2)
    R:         np.ndarray
    t:         np.ndarray   # (3,)
    scale:     float
    reproj:    float
    accepted:  bool
    frame_idx: int
    confidence: float       # normalised 0-1 (1 = best)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Camera / calibration
# ─────────────────────────────────────────────────────────────────────────────
class Camera:
    def __init__(self, K: np.ndarray, out_size: tuple[int, int] = (640, 480)):
        self.K        = K.astype(np.float64)
        self.out_size = out_size

    @classmethod
    def from_tum_file(cls, path: str) -> "Camera":
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        fx_n, fy_n, cx_n, cy_n, omega = map(float, lines[0].split())
        # The output size is always the last non-empty line, both in original
        # TUM camera.txt files (4 lines) and in files written by CalibrationHelper.
        out_w, out_h = map(int, lines[-1].split())
        K = np.array([
            [fx_n * out_w,      0.,      cx_n * out_w],
            [    0.,       fy_n * out_h, cy_n * out_h],
            [    0.,            0.,          1.       ],
        ])
        print(f"[CALIB] TUM file  fx={K[0,0]:.2f} fy={K[1,1]:.2f} "
              f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}  size={out_w}x{out_h}")
        if abs(omega) > 0.01:
            print("[CALIB] WARNING: omega != 0 -> fisheye distortion.")
        return cls(K, (out_w, out_h))

    @classmethod
    def from_preset(cls, name: str, out_size=(640, 480)) -> "Camera":
        K = PRESETS[name]
        print(f"[CALIB] preset={name}  fx={K[0,0]:.2f} fy={K[1,1]:.2f}")
        return cls(K, out_size)

    @classmethod
    def from_params(cls, fx, fy, cx, cy, out_size=(640, 480)) -> "Camera":
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        print(f"[CALIB] manual  fx={fx}  fy={fy}  cx={cx}  cy={cy}")
        return cls(K, out_size)

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 70.0) -> "Camera":
        """
        Estimate K from a known/assumed horizontal field of view.
        Typical: laptop webcam 70 deg, iPhone rear 76 deg, Android mid 68 deg.
        """
        fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
        fy = fx
        cx, cy = width / 2.0, height / 2.0
        print(f"[CALIB] Estimated from FOV={hfov_deg} deg  "
              f"fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}\n"
              "  (Run --calibrate for accurate intrinsics)")
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        return cls(K, (width, height))

    def proj_matrix(self, R=None, t=None) -> np.ndarray:
        if R is None: R = np.eye(3)
        if t is None: t = np.zeros((3, 1))
        return self.K @ np.hstack((R, t.reshape(3, 1)))


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Frame sources (files + live)
# ─────────────────────────────────────────────────────────────────────────────
class FrameSource:
    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError
    def release(self): pass
    @property
    def n_frames(self) -> int: return -1


class ImageFolderSource(FrameSource):
    EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

    def __init__(self, folder: str, out_size: tuple[int, int] = (640, 480)):
        self.paths = sorted([
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith(self.EXTS)
        ])
        if not self.paths:
            sys.exit(f"[ERROR] No images found in {folder}")
        self.out_size = out_size
        self._idx = 0
        print(f"[SOURCE] {len(self.paths)} images in {folder}")

    def read(self) -> Optional[np.ndarray]:
        if self._idx >= len(self.paths):
            return None
        img = cv.imread(self.paths[self._idx], cv.IMREAD_GRAYSCALE)
        self._idx += 1
        if img is None:
            return None
        if (img.shape[1], img.shape[0]) != self.out_size:
            img = cv.resize(img, self.out_size)
        return img

    @property
    def n_frames(self) -> int:
        return len(self.paths)


class VideoSource(FrameSource):
    def __init__(self, path: str, out_size: tuple[int, int] = (640, 480)):
        self.cap = cv.VideoCapture(path)
        if not self.cap.isOpened():
            sys.exit(f"[ERROR] Cannot open video: {path}")
        self.out_size = out_size
        self._n = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
        print(f"[SOURCE] Video {path}  ({self._n} frames)")

    def read(self) -> Optional[np.ndarray]:
        ret, frame = self.cap.read()
        if not ret:
            return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if (gray.shape[1], gray.shape[0]) != self.out_size:
            gray = cv.resize(gray, self.out_size)
        return gray

    def release(self): self.cap.release()

    @property
    def n_frames(self) -> int: return self._n


def _open_capture(index_or_url, out_size=(640, 480)):
    """Open a VideoCapture, set resolution, and warm it up."""
    cap = cv.VideoCapture(index_or_url)
    if not cap.isOpened():
        return None
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  out_size[0])
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, out_size[1])
    for _ in range(3):
        cap.read()
    return cap


class LiveWebcamSource(FrameSource):
    """Reads frames from a laptop / USB webcam in real time."""

    def __init__(self, device_index: int = 0,
                 out_size: tuple[int, int] = (640, 480),
                 fps_target: int = 30):
        self.out_size = out_size
        cap = _open_capture(device_index, out_size)
        if cap is None:
            sys.exit(f"[ERROR] Cannot open webcam index {device_index}. "
                     "Try --device 1 if you have multiple cameras.")
        cap.set(cv.CAP_PROP_FPS, fps_target)
        self._cap = cap
        aw = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        af = cap.get(cv.CAP_PROP_FPS)
        print(f"[SOURCE] Webcam #{device_index}  {aw}x{ah} @ {af:.0f} fps")

    def read(self) -> Optional[np.ndarray]:
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if (gray.shape[1], gray.shape[0]) != self.out_size:
            gray = cv.resize(gray, self.out_size)
        return gray

    def release(self):
        self._cap.release()


class IPCameraSource(FrameSource):
    """
    MJPEG/RTSP stream from a phone camera app.
      Android IP Webcam : http://<IP>:8080/video
      Android DroidCam  : http://<IP>:4747/mjpegfeed
      iPhone Camo       : USB virtual camera (use webcam source) or Wi-Fi URL
    """

    TEMPLATES = {
        "ipwebcam":  "http://{ip}:{port}/video",
        "droidcam":  "http://{ip}:{port}/mjpegfeed",
        "camo":      "http://{ip}:{port}/stream.mjpeg",
        "generic":   "http://{ip}:{port}/video",
    }

    def __init__(self, url: str,
                 out_size: tuple[int, int] = (640, 480),
                 reconnect_tries: int = 5):
        self.url              = url
        self.out_size         = out_size
        self._reconnect_tries = reconnect_tries
        self._cap             = self._connect()

    @classmethod
    def from_parts(cls, ip: str, port: int = 8080,
                   app: str = "ipwebcam",
                   out_size=(640, 480)) -> "IPCameraSource":
        template = cls.TEMPLATES.get(app, cls.TEMPLATES["generic"])
        url = template.format(ip=ip, port=port)
        print(f"[SOURCE] Phone stream URL: {url}")
        return cls(url, out_size)

    def _connect(self) -> cv.VideoCapture:
        for attempt in range(1, self._reconnect_tries + 1):
            print(f"[SOURCE] Connecting to {self.url}  (attempt {attempt})...")
            cap = _open_capture(self.url, self.out_size)
            if cap is not None:
                ok, _ = cap.read()
                if ok:
                    print("[SOURCE] Phone camera connected")
                    return cap
                cap.release()
            time.sleep(1.5)
        sys.exit(
            f"[ERROR] Could not connect to phone camera at {self.url}\n"
            "  - Make sure your phone and laptop are on the same Wi-Fi network.\n"
            "  - Check the IP address and port in the camera app settings.\n"
            "  - Disable mobile data on the phone (can cause routing issues).\n"
            "  - Try opening the URL in a browser first to confirm the stream works."
        )

    def read(self) -> Optional[np.ndarray]:
        ret, frame = self._cap.read()
        if not ret or frame is None:
            print("[SOURCE] Stream dropped - reconnecting...")
            self._cap.release()
            self._cap = self._connect()
            ret, frame = self._cap.read()
            if not ret:
                return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if (gray.shape[1], gray.shape[0]) != self.out_size:
            gray = cv.resize(gray, self.out_size)
        return gray

    def release(self):
        self._cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Checkerboard calibration helper
# ─────────────────────────────────────────────────────────────────────────────
class CalibrationHelper:
    """
    Interactive checkerboard calibration.
    SPACE = capture (need >= 15)   C = compute   Q/ESC = quit
    """

    def __init__(self,
                 source: FrameSource,
                 board_shape: tuple[int, int] = (9, 6),   # inner corners
                 square_mm: float = 25.0,
                 out_file: str = "live_cam.txt",
                 min_captures: int = 15):
        self._source       = source
        self._board        = board_shape
        self._sq           = square_mm / 1000.0
        self._out_file     = out_file
        self._min_captures = min_captures

        bw, bh = board_shape
        self._obj_pts_proto = np.zeros((bw * bh, 3), np.float32)
        self._obj_pts_proto[:, :2] = np.mgrid[0:bw, 0:bh].T.reshape(-1, 2) * self._sq

        self._obj_pts: list[np.ndarray] = []
        self._img_pts: list[np.ndarray] = []
        self._img_size: Optional[tuple[int, int]] = None

    def run(self) -> Optional[Camera]:
        crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        win  = "Calibration  |  SPACE=capture  C=compute  Q=quit"
        cv.namedWindow(win, cv.WINDOW_NORMAL)

        print(
            "\n[CALIB] Calibration mode\n"
            f"  Board: {self._board[0]}x{self._board[1]} inner corners, "
            f"{self._sq*1000:.0f} mm squares\n"
            f"  Target: >={self._min_captures} captures from different angles\n"
            "  SPACE=capture  C=compute  Q=quit\n"
        )

        while True:
            frame = self._source.read()
            if frame is None:
                break

            display = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
            n       = len(self._obj_pts)

            found, corners = cv.findChessboardCorners(
                frame, self._board, cv.CALIB_CB_FAST_CHECK)

            if found:
                cv.drawChessboardCorners(display, self._board, corners, found)
                msg_color = (0, 220, 0)
            else:
                msg_color = (0, 80, 220)

            cv.putText(
                display,
                f"Captures: {n}/{self._min_captures}  "
                f"{'[BOARD FOUND]' if found else '[no board]'}",
                (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, msg_color, 2, cv.LINE_AA,
            )

            cv.imshow(win, display)
            key = cv.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                print("[CALIB] Quit - no calibration saved.")
                break

            if key == ord(" ") and found:
                if self._img_size is None:
                    self._img_size = (frame.shape[1], frame.shape[0])
                corners_sub = cv.cornerSubPix(frame, corners, (11, 11), (-1, -1), crit)
                self._obj_pts.append(self._obj_pts_proto.copy())
                self._img_pts.append(corners_sub)
                print(f"  Captured {len(self._obj_pts)}")
                cv.rectangle(display, (0, 0),
                             (display.shape[1], display.shape[0]),
                             (0, 220, 0), 8)
                cv.imshow(win, display)
                cv.waitKey(200)

            if key == ord("c"):
                if len(self._obj_pts) < self._min_captures:
                    print(f"[CALIB] Need {self._min_captures} captures, "
                          f"have {len(self._obj_pts)}. Keep going.")
                    continue
                cam = self._compute()
                cv.destroyWindow(win)
                return cam

        cv.destroyWindow(win)
        return None

    def _compute(self) -> Optional[Camera]:
        w, h = self._img_size
        print(f"\n[CALIB] Computing from {len(self._obj_pts)} captures...")
        ret, K, dist, _, _ = cv.calibrateCamera(
            self._obj_pts, self._img_pts, (w, h), None, None)
        if K is None:
            print("[CALIB] Calibration FAILED.")
            return None

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        quality = "GOOD" if ret < 1.0 else "ACCEPTABLE" if ret < 2.0 else "HIGH - recapture"
        print(f"[CALIB] RMS reprojection error : {ret:.4f} px  ({quality})\n"
              f"  fx={fx:.2f}  fy={fy:.2f}  cx={cx:.2f}  cy={cy:.2f}\n"
              f"  dist={dist.ravel().round(5).tolist()}")

        # TUM-style file (normalised intrinsics).  Layout:
        #   line 1: fx_n fy_n cx_n cy_n omega(=0)
        #   line 2: distortion coefficients (informational)
        #   line 3: out_w out_h   (read back by Camera.from_tum_file)
        d = dist.ravel()
        d = np.concatenate([d, np.zeros(max(0, 4 - len(d)))])
        with open(self._out_file, "w") as f:
            f.write(f"{fx / w:.8f} {fy / h:.8f} {cx / w:.8f} {cy / h:.8f} 0.0\n")
            f.write(f"{d[0]:.8f} {d[1]:.8f} {d[2]:.8f} {d[3]:.8f}\n")
            f.write(f"{w} {h}\n")

        print(f"[CALIB] Saved -> {self._out_file}")
        print(f"  -> Next time run:  python vo_system.py --source webcam "
              f"--calib_file {self._out_file}")
        return Camera(K, (w, h))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Feature tracker (FAST + LK)
# ─────────────────────────────────────────────────────────────────────────────
class Tracker:
    def __init__(self):
        self._fast = cv.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
        self._pts: Optional[np.ndarray] = None

    def detect(self, img: np.ndarray) -> np.ndarray:
        kps = self._fast.detect(img, None)
        if not kps:
            return np.empty((0, 2), dtype=np.float32)
        kps = sorted(kps, key=lambda k: k.response, reverse=True)[:MAX_DETECT_PTS]
        pts = cv.KeyPoint_convert(kps)
        self._pts = pts
        return pts

    def track(self, img_prev: np.ndarray, img_curr: np.ndarray,
              pts: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if pts is None or len(pts) == 0:
            return None, None
        pts = pts[:MAX_TRACKED_PTS]
        p0 = pts.reshape(-1, 1, 2).astype(np.float32)
        p1, status, _ = cv.calcOpticalFlowPyrLK(img_prev, img_curr, p0, None, **LK_PARAMS)
        if p1 is None or status is None:
            return None, None
        h, w = img_curr.shape[:2]
        p0f = p0.reshape(-1, 2)
        p1f = p1.reshape(-1, 2)
        good = np.where(
            (status.ravel() == 1) &
            (p1f[:, 0] >= 0) & (p1f[:, 0] < w) &
            (p1f[:, 1] >= 0) & (p1f[:, 1] < h)
        )[0]
        if len(good) < 8:
            return None, None
        return p0f[good], p1f[good]

    def update_pts(self, pts: np.ndarray): self._pts = pts

    @property
    def current_pts(self) -> Optional[np.ndarray]: return self._pts


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Geometry / pose estimation
# ─────────────────────────────────────────────────────────────────────────────
class PoseEstimator:
    def __init__(self, camera: Camera):
        self.K = camera.K

    def estimate(self, pts1, pts2):
        if len(pts1) < 8:
            return None, None, None, None
        E, mask = cv.findEssentialMat(
            pts2, pts1, self.K,
            method=cv.RANSAC, prob=0.999, threshold=1.0
        )
        if E is None or mask is None:
            return None, None, None, None
        m = mask.ravel().astype(bool)
        p1, p2 = pts1[m], pts2[m]
        if len(p1) < 8:
            return None, None, None, None
        _, R, t, pose_mask = cv.recoverPose(E, p1, p2, self.K)
        pm = pose_mask.ravel() > 0
        p1f, p2f = p1[pm], p2[pm]
        if len(p1f) < 8:
            return None, None, None, None
        return R, t.flatten(), p1f, p2f

    def triangulate(self, pts1, pts2, R=None, t=None):
        P0 = (self.K @ np.eye(3, 4)).astype(np.float32)
        if R is None:
            P1 = P0.copy()
        else:
            P1 = (self.K @ np.hstack((R, t.reshape(3, 1)))).astype(np.float32)
        p1 = np.ascontiguousarray(pts1.T, dtype=np.float32)
        p2 = np.ascontiguousarray(pts2.T, dtype=np.float32)
        if p1.shape[1] < 2:
            return np.zeros((4, 0), dtype=np.float32)
        return cv.triangulatePoints(P0, P1, p1, p2)

    @staticmethod
    def hom_to_3d(cloud4):
        w   = cloud4[3:4, :] + 1e-8
        xyz = cloud4[:3, :] / w
        mask = (xyz[2, :] > DEPTH_NEAR) & (xyz[2, :] < DEPTH_FAR)
        return xyz, mask

    def reprojection_error(self, pts1, pts2, R, t):
        if pts1 is None or len(pts1) < 4:
            return 0.0
        cloud4 = self.triangulate(pts1, pts2, R, t)
        if cloud4.shape[1] == 0:
            return 0.0
        w   = cloud4[3:4, :] + 1e-8
        xyz = (cloud4[:3, :] / w).T.astype(np.float64)
        rvec, _ = cv.Rodrigues(R)
        proj, _ = cv.projectPoints(xyz, rvec, t.reshape(3, 1).astype(np.float64),
                                   self.K.astype(np.float64), None)
        return float(np.mean(np.linalg.norm(pts2 - proj.reshape(-1, 2), axis=1)))

    def relative_scale(self, cloud_old4, cloud_new4):
        xyz_o, mask_o = self.hom_to_3d(cloud_old4)
        xyz_n, mask_n = self.hom_to_3d(cloud_new4)
        co = xyz_o[:, mask_o]
        cn = xyz_n[:, mask_n]
        s  = min(co.shape[1], cn.shape[1])
        if s < 2:
            return 1.0
        co, cn = co[:, :s], cn[:, :s]
        d_old  = np.linalg.norm(co[:, 1:] - co[:, :-1], axis=0)
        d_new  = np.linalg.norm(cn[:, 1:] - cn[:, :-1], axis=0) + 1e-8
        ratios = d_old / d_new
        return float(np.clip(np.median(ratios), MIN_SCALE, MAX_SCALE))

    @staticmethod
    def pose_is_valid(t_vec: np.ndarray, scale: float, reproj: float) -> bool:
        if np.linalg.norm(t_vec) < 1e-6:
            return False
        return scale > MIN_SCALE and reproj < MAX_REPROJ_PX


# ─────────────────────────────────────────────────────────────────────────────
# 6.  [NOVEL 1]  Drift-Aware Confidence Mapper
# ─────────────────────────────────────────────────────────────────────────────
class ConfidenceMapper:
    """
    Converts per-frame reprojection error into a trajectory confidence signal:
    per-frame history, a green/yellow/red colour, and a running EMA score.
    """

    # BGR colours for OpenCV
    COLOR_GREEN  = (30,  210,  60)
    COLOR_YELLOW = (0,   200, 230)
    COLOR_RED    = (30,   40, 220)

    def __init__(self):
        self._reproj_history: list[float] = []
        self._conf_history:   list[float] = []
        self._running_conf:   float       = 1.0

    def update(self, reproj: float) -> tuple[float, tuple[int, int, int]]:
        conf = self._reproj_to_conf(reproj)
        self._running_conf = (1 - CONF_SMOOTH) * self._running_conf + CONF_SMOOTH * conf
        self._reproj_history.append(reproj)
        self._conf_history.append(conf)
        return conf, self._conf_to_color(conf)

    @property
    def running_confidence(self) -> float:
        return self._running_conf

    @property
    def history(self) -> tuple[list[float], list[float]]:
        return self._reproj_history, self._conf_history

    @staticmethod
    def conf_to_rgb(conf: float) -> tuple[float, float, float]:
        """Matplotlib RGB: 0.0 -> red, 0.5 -> yellow, 1.0 -> green."""
        if conf >= 0.5:
            t = (conf - 0.5) * 2.0
            return (1.0 - t, 1.0, 0.0)
        else:
            t = conf * 2.0
            return (1.0, t, 0.0)

    @staticmethod
    def _reproj_to_conf(reproj: float) -> float:
        return float(np.clip(1.0 - reproj / MAX_REPROJ_PX, 0.0, 1.0))

    @staticmethod
    def _conf_to_color(conf: float) -> tuple[int, int, int]:
        # conf_green  = 1 - 0.8/2.0 = 0.60
        # conf_yellow = 1 - 1.6/2.0 = 0.20
        if conf >= (1.0 - LOW_REPROJ / MAX_REPROJ_PX):
            return ConfidenceMapper.COLOR_GREEN
        elif conf >= (1.0 - HIGH_REPROJ / MAX_REPROJ_PX):
            return ConfidenceMapper.COLOR_YELLOW
        else:
            return ConfidenceMapper.COLOR_RED


# ─────────────────────────────────────────────────────────────────────────────
# 7.  [NOVEL 2]  Motion Pattern Heatmap
# ─────────────────────────────────────────────────────────────────────────────
class MotionHeatmap:
    """
    Accumulates camera XZ positions in a 2-D grid (visit count + speed).
    World bounds auto-expand; the grid is rebuilt only when the bbox grows.
    """

    def __init__(self, cells: int = HEATMAP_CELLS):
        self.cells = cells
        self._grid_count = np.zeros((cells, cells), dtype=np.float32)
        self._grid_vel   = np.zeros((cells, cells), dtype=np.float32)
        self._xz_history: list[tuple[float, float]] = []
        self._xmin = self._xmax = 0.0
        self._zmin = self._zmax = 0.0
        self._initialized = False
        self._bbox_dirty = False

    def update(self, pos: np.ndarray):
        x, z = float(pos[0]), float(pos[2])

        if self._xz_history:
            px, pz = self._xz_history[-1]
            vel = float(np.hypot(x - px, z - pz))
        else:
            vel = 0.0

        self._xz_history.append((x, z))

        if not self._initialized:
            self._xmin = self._xmax = x
            self._zmin = self._zmax = z
            self._initialized = True
            self._bbox_dirty = False
        else:
            grew = False
            if x < self._xmin: self._xmin = x; grew = True
            if x > self._xmax: self._xmax = x; grew = True
            if z < self._zmin: self._zmin = z; grew = True
            if z > self._zmax: self._zmax = z; grew = True
            if grew:
                self._bbox_dirty = True
                return

        ci, cj = self._world_to_cell(x, z)
        if 0 <= ci < self.cells and 0 <= cj < self.cells:
            self._grid_count[ci, cj] += 1.0
            self._grid_vel[ci, cj]   += vel

    def render(self, size: int = HEATMAP_WIN_PX) -> np.ndarray:
        if self._bbox_dirty:
            self._rebuild_grid()

        count = self._grid_count
        if count.max() < 1e-6:
            return np.zeros((size, size, 3), dtype=np.uint8)

        norm    = count / count.max()
        blurred = cv.GaussianBlur(norm, (HEATMAP_BLUR_K, HEATMAP_BLUR_K), 0)
        heat8   = (blurred * 255).astype(np.uint8)
        coloured = cv.applyColorMap(heat8, cv.COLORMAP_JET)
        coloured = cv.resize(coloured, (size, size), interpolation=cv.INTER_LINEAR)

        step = size // self.cells
        for i in range(0, size, step):
            cv.line(coloured, (0, i), (size, i), (30, 30, 30), 1)
            cv.line(coloured, (i, 0), (i, size), (30, 30, 30), 1)

        if self._xz_history:
            x, z = self._xz_history[-1]
            ci, cj = self._world_to_cell(x, z)
            if 0 <= ci < self.cells and 0 <= cj < self.cells:
                px = int(cj * step + step // 2)
                py = int(ci * step + step // 2)
                cv.circle(coloured, (px, py), 6, (255, 255, 255), -1, cv.LINE_AA)
                cv.circle(coloured, (px, py), 6, (0, 0, 0), 1, cv.LINE_AA)

        return coloured

    def get_grid(self) -> np.ndarray:
        if self._bbox_dirty:
            self._rebuild_grid()
        g = self._grid_count.copy()
        if g.max() > 0:
            g /= g.max()
        return g

    @property
    def high_traffic_cells(self) -> int:
        """Cells visited more than 5% of the maximum visit count."""
        if self._grid_count.max() < 1:
            return 0
        threshold = self._grid_count.max() * 0.05
        return int((self._grid_count > threshold).sum())

    def _world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        xrange = max(self._xmax - self._xmin, 1e-3)
        zrange = max(self._zmax - self._zmin, 1e-3)
        ci = int((z - self._zmin) / zrange * (self.cells - 1))
        cj = int((x - self._xmin) / xrange * (self.cells - 1))
        return ci, cj

    def _rebuild_grid(self):
        self._grid_count[:] = 0
        self._grid_vel[:]   = 0
        for idx, (x, z) in enumerate(self._xz_history):
            ci, cj = self._world_to_cell(x, z)
            if 0 <= ci < self.cells and 0 <= cj < self.cells:
                self._grid_count[ci, cj] += 1.0
                if idx > 0:
                    px, pz = self._xz_history[idx - 1]
                    self._grid_vel[ci, cj] += float(np.hypot(x - px, z - pz))
        self._bbox_dirty = False


# ─────────────────────────────────────────────────────────────────────────────
# 8.  VO pipeline (stateful pose accumulation)
# ─────────────────────────────────────────────────────────────────────────────
class VOPipeline:
    def __init__(self, camera: Camera):
        self.camera    = camera
        self.tracker   = Tracker()
        self.estimator = PoseEstimator(camera)

        self.pose = Pose()

        self.traj:  deque[np.ndarray] = deque(maxlen=MAX_TRAJ_PTS)
        self.cloud: deque[list]       = deque(maxlen=MAX_CLOUD_PTS)

        self.reproj_log:      list[float] = []
        self.confidence_log:  list[float] = []
        self.color_log:       list[tuple] = []

        self._img_curr:    Optional[np.ndarray] = None
        self._prev_cloud4: Optional[np.ndarray] = None
        self._frame_idx    = 0
        self._accepted     = 0
        self._consec_fail  = 0

        self.traj.append(np.zeros(3))

    def bootstrap(self, img0: np.ndarray, img1: np.ndarray) -> bool:
        pts0 = self.tracker.detect(img0)
        p0, p1 = self.tracker.track(img0, img1, pts0)
        if p0 is None:
            return False
        R, t, p0, p1 = self.estimator.estimate(p0, p1)
        if R is None:
            return False
        self.pose = Pose(R.copy(), t.copy())
        self.traj.append(t.copy())
        self._prev_cloud4 = self.estimator.triangulate(p0, p1, R, t)
        self.tracker.update_pts(p1)
        self._img_curr  = img1
        self._frame_idx = 1
        print("[INIT] Bootstrap OK - VO loop starting.")
        return True

    def process(self, img_next: np.ndarray,
                conf_mapper: "ConfidenceMapper",
                heatmap: "MotionHeatmap") -> Optional[FramePair]:
        img_curr = self._img_curr
        curr_pts = self.tracker.current_pts

        if curr_pts is None or len(curr_pts) < MIN_TRACKED_PTS:
            curr_pts = self.tracker.detect(img_curr)

        p_prev, p_curr = self.tracker.track(img_curr, img_next, curr_pts)
        if p_prev is None:
            self._on_fail(img_next)
            return None

        R, t, p_prev, p_curr = self.estimator.estimate(p_prev, p_curr)
        if R is None:
            self._on_fail(img_next)
            return None

        self._consec_fail = 0

        new_cloud4 = self.estimator.triangulate(p_prev, p_curr, R, t)
        scale      = self.estimator.relative_scale(self._prev_cloud4, new_cloud4)
        reproj     = self.estimator.reprojection_error(p_prev, p_curr, R, t)
        accepted   = self.estimator.pose_is_valid(t, scale, reproj)

        # [NOVEL 1]
        conf, color = conf_mapper.update(reproj)
        self.reproj_log.append(reproj)
        self.confidence_log.append(conf)
        self.color_log.append(color)

        R_prev = self.pose.R.copy()
        t_prev = self.pose.t.copy()

        if accepted:
            self.pose.t = self.pose.t + scale * (self.pose.R @ t)
            self.pose.R = self.pose.R @ R
            self._accepted += 1

            xyz, valid = self.estimator.hom_to_3d(new_cloud4)
            if valid.any():
                wpts = (R_prev @ xyz[:, valid]) + t_prev.reshape(3, 1)
                for pt in wpts.T:
                    self.cloud.append(pt.tolist())

        self.traj.append(self.pose.t.copy())

        # [NOVEL 2]
        heatmap.update(self.pose.t)

        self._prev_cloud4 = new_cloud4
        self.tracker.update_pts(p_curr)
        self._img_curr  = img_next
        self._frame_idx += 1

        return FramePair(
            img_prev=img_curr, img_curr=img_next,
            pts_prev=p_prev, pts_curr=p_curr,
            R=R, t=t, scale=scale, reproj=reproj,
            accepted=accepted, frame_idx=self._frame_idx,
            confidence=conf,
        )

    def _on_fail(self, img_next: np.ndarray):
        self._consec_fail += 1
        self.tracker.update_pts(self.tracker.detect(img_next))
        self._img_curr  = img_next
        self._frame_idx += 1

    @property
    def failed(self) -> bool:
        return self._consec_fail > 20

    @property
    def stats(self) -> dict:
        return {
            "frame":    self._frame_idx,
            "accepted": self._accepted,
            "cloud":    len(self.cloud),
            "traj":     len(self.traj),
            "pos":      self.pose.t,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Live visualizer (three OpenCV windows, throttled)
# ─────────────────────────────────────────────────────────────────────────────
class Visualizer:
    _PAD = 0.80

    def __init__(self, traj_w=900, traj_h=500):
        self.W, self.H = traj_w, traj_h
        self._canvas   = np.full((traj_h, traj_w, 3), 18, dtype=np.uint8)

        self._pts:    list[tuple[float, float]]  = []
        self._colors: list[tuple[int, int, int]] = []
        self._px_pts: list[tuple[int, int]]      = []

        self._scale       = 5.0
        self._ox          = traj_w // 2
        self._oz          = traj_h // 2
        self._prev_cursor_idx: int = -1
        self._draw_origin()

    def update_traj(self, pos: np.ndarray, color: tuple[int, int, int]):
        wx, wz = float(pos[0]), float(pos[2])
        self._pts.append((wx, wz))
        self._colors.append(color)

        if len(self._pts) > MAX_TRAJ_PTS:
            self._pts    = self._pts[-MAX_TRAJ_PTS:]
            self._colors = self._colors[-MAX_TRAJ_PTS:]
            self._px_pts = self._px_pts[-MAX_TRAJ_PTS:]

        px, pz = self._to_px(wx, wz)
        self._px_pts.append((px, pz))

        off_canvas = (px < 30 or px > self.W - 30 or pz < 30 or pz > self.H - 30)

        if off_canvas:
            self._redraw_all()
        elif len(self._pts) >= 2:
            p0 = self._px_pts[-2]
            cv.line(self._canvas, p0, (px, pz), color, 2, cv.LINE_AA)
            self._draw_cursor(len(self._pts) - 1)
            self._draw_hud_conf()

    def traj_frame(self) -> np.ndarray:
        return self._canvas

    @staticmethod
    def features_frame(pair: FramePair) -> np.ndarray:
        h, w = pair.img_curr.shape
        canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
        canvas[:, :w]  = cv.cvtColor(pair.img_prev, cv.COLOR_GRAY2BGR)
        canvas[:, w:]  = cv.cvtColor(pair.img_curr, cv.COLOR_GRAY2BGR)
        cv.line(canvas, (w, 0), (w, h), (50, 50, 50), 1)

        step = max(1, len(pair.pts_prev) // 100)
        for p1, p2 in zip(pair.pts_prev[::step], pair.pts_curr[::step]):
            x1, y1 = int(p1[0]),      int(p1[1])
            x2, y2 = int(p2[0]) + w,  int(p2[1])
            cv.line(canvas, (x1, y1), (x2, y2), (0, 180, 0), 1, cv.LINE_AA)
            cv.circle(canvas, (x1, y1), 2, (255, 150, 0), -1)
            cv.circle(canvas, (x2, y2), 2, (0,  120, 255), -1)

        status_col = (0, 210, 80) if pair.accepted else (0, 60, 220)
        tag = "OK  " if pair.accepted else "SKIP"
        cv.putText(
            canvas,
            f"Frame {pair.frame_idx}  [{tag}]  "
            f"reproj={pair.reproj:.2f}px  "
            f"conf={pair.confidence:.2f}  "
            f"scale={pair.scale:.3f}  "
            f"tracked={len(pair.pts_prev)}",
            (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.60, status_col, 2, cv.LINE_AA,
        )
        return canvas

    def show(self, pair: FramePair, heatmap: "MotionHeatmap"):
        feat     = self.features_frame(pair)
        heat_img = heatmap.render()
        cv.imshow("VO  |  Features    (Q=quit)", feat)
        cv.imshow("VO  |  Trajectory  (Q=quit)", self._canvas)
        cv.imshow("VO  |  Heatmap     (Q=quit)", heat_img)

    def _to_px(self, wx, wz):
        return (int(self._ox + wx * self._scale),
                int(self._oz - wz * self._scale))

    def _draw_origin(self):
        o = (self._ox, self._oz)
        cv.circle(self._canvas, o, 5, (70, 70, 70), -1)
        cv.putText(self._canvas, "O", (o[0]+8, o[1]+5),
                   cv.FONT_HERSHEY_SIMPLEX, 0.38, (70, 70, 70), 1)

    def _draw_cursor(self, idx: int):
        # erase old cursor by repainting its segment
        if 1 <= self._prev_cursor_idx < len(self._px_pts):
            i = self._prev_cursor_idx
            col = self._colors[i] if i < len(self._colors) else ConfidenceMapper.COLOR_GREEN
            cv.line(self._canvas, self._px_pts[i - 1], self._px_pts[i], col, 2, cv.LINE_AA)

        px = self._px_pts[idx]
        cv.circle(self._canvas, px, 3, (0, 160, 255), -1, cv.LINE_AA)
        cv.circle(self._canvas, px, 3, (255, 255, 255), 1, cv.LINE_AA)
        self._prev_cursor_idx = idx

    def _draw_hud_conf(self):
        bar_h = 26
        self._canvas[self.H - bar_h:self.H, :] = 18
        n   = len(self._pts)
        m   = 1.0 / max(self._scale, 1e-6)
        pos = self._pts[-1] if self._pts else (0, 0)

        if self._colors:
            green_count  = sum(1 for c in self._colors if c == ConfidenceMapper.COLOR_GREEN)
            avg_conf_pct = int(100 * green_count / len(self._colors))
        else:
            avg_conf_pct = 100

        cv.putText(
            self._canvas,
            f"X={pos[0]:.2f}  Z={pos[1]:.2f}  |  {n} pts  |  "
            f"1px={m:.3f}m  |  "
            f"conf={avg_conf_pct}%  |  "
            f"green=good  yellow=ok  red=drift",
            (10, self.H - 8),
            cv.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv.LINE_AA,
        )

    def _redraw_all(self):
        pts = self._pts
        if not pts:
            return
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        sx = max(max(xs) - min(xs), 1.0)
        sz = max(max(zs) - min(zs), 1.0)
        self._scale = min(self.W * self._PAD / sx, self.H * self._PAD / sz)
        cx = (max(xs) + min(xs)) / 2
        cz = (max(zs) + min(zs)) / 2
        self._ox = int(self.W / 2 - cx * self._scale)
        self._oz = int(self.H / 2 + cz * self._scale)
        self._canvas[:] = 18
        self._prev_cursor_idx = -1

        step = max(10, int(40 / max(self._scale, 1e-6)))
        for v in range(-1000, 1001, step):
            cv.line(self._canvas, self._to_px(v, -1000), self._to_px(v, 1000), (30, 30, 30), 1)
            cv.line(self._canvas, self._to_px(-1000, v), self._to_px(1000, v), (30, 30, 30), 1)

        self._draw_origin()
        self._px_pts = [self._to_px(x, z) for x, z in pts]

        for i in range(1, len(pts)):
            color = self._colors[i] if i < len(self._colors) else ConfidenceMapper.COLOR_GREEN
            cv.line(self._canvas, self._px_pts[i - 1], self._px_pts[i],
                    color, 2, cv.LINE_AA)

        sx2, sz2 = self._px_pts[0]
        cv.circle(self._canvas, (sx2, sz2), 7, (0, 255, 80), -1, cv.LINE_AA)

        self._draw_cursor(len(pts) - 1)
        self._draw_hud_conf()


# ─────────────────────────────────────────────────────────────────────────────
# 10.  Final plot (3-panel matplotlib PNG)
# ─────────────────────────────────────────────────────────────────────────────
def save_plot(traj: list[np.ndarray],
              cloud: list,
              pipeline: "VOPipeline",
              heatmap: "MotionHeatmap",
              out_path: str = "vo_result.png"):
    """Left: drift-coloured trajectory | Centre: point cloud | Right: heatmap."""
    from matplotlib.patches import Patch

    xs = [p[0] for p in traj]
    zs = [p[2] for p in traj]

    fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor="#0e0e0e")
    for ax in axes:
        ax.set_facecolor("#111")
        ax.tick_params(colors="#888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    # Left: drift-coloured trajectory
    ax = axes[0]
    conf_log = pipeline.confidence_log

    if len(conf_log) >= len(xs) - 1:
        for i in range(1, len(xs)):
            conf = conf_log[i - 1] if (i - 1) < len(conf_log) else 1.0
            rgb  = ConfidenceMapper.conf_to_rgb(conf)
            ax.plot([xs[i-1], xs[i]], [zs[i-1], zs[i]],
                    color=rgb, linewidth=1.5, solid_capstyle="round")
    else:
        ax.plot(xs, zs, color="#00d47a", linewidth=1.0)

    ax.scatter([xs[0]],  [zs[0]],  c="#00ff88", s=80, zorder=5)
    ax.scatter([xs[-1]], [zs[-1]], c="#ff4455", s=80, zorder=5)

    legend_elements = [
        Patch(facecolor=(0, 1, 0), label="High confidence"),
        Patch(facecolor=(1, 1, 0), label="Medium confidence"),
        Patch(facecolor=(1, 0, 0), label="High drift"),
        Patch(facecolor="#00ff88", label="Start"),
        Patch(facecolor="#ff4455", label="End"),
    ]
    ax.legend(handles=legend_elements, facecolor="#222", labelcolor="#ccc", fontsize=8)
    ax.set_xlabel("X (m)", color="#888")
    ax.set_ylabel("Z (m, forward)", color="#888")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.3, color="#555")

    if conf_log:
        ax.set_title(f"Drift-Aware Trajectory (X vs Z)\n"
                     f"Mean confidence: {np.mean(conf_log):.2%}",
                     color="#ccc", fontsize=10)
    else:
        ax.set_title("Drift-Aware Trajectory (X vs Z)", color="#ccc", fontsize=11)

    # Centre: sparse point cloud
    ax2 = axes[1]
    if cloud:
        cp  = np.array(cloud)
        idx = np.random.choice(len(cp), min(len(cp), 10000), replace=False)
        sc  = ax2.scatter(cp[idx, 0], cp[idx, 2], c=cp[idx, 1],
                          s=0.6, cmap="plasma", alpha=0.7)
        cb  = plt.colorbar(sc, ax=ax2)
        cb.ax.yaxis.set_tick_params(color="#888")
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="#888")
        cb.set_label("Y (height)", color="#888")
    ax2.set_title(f"Sparse Point Cloud  ({len(cloud)} pts)", color="#ccc")
    ax2.set_xlabel("X", color="#888")
    ax2.set_ylabel("Z", color="#888")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, linewidth=0.2, alpha=0.3, color="#555")

    # Right: motion heatmap
    ax3 = axes[2]
    grid = heatmap.get_grid()
    im = ax3.imshow(grid, origin="lower", cmap="jet",
                    interpolation="gaussian", vmin=0, vmax=1, aspect="equal")
    cb3 = plt.colorbar(im, ax=ax3)
    cb3.ax.yaxis.set_tick_params(color="#888")
    plt.setp(cb3.ax.yaxis.get_ticklabels(), color="#888")
    cb3.set_label("Visit frequency (normalised)", color="#888")
    ax3.set_title(f"Motion Heatmap - {heatmap.high_traffic_cells} high-traffic zones",
                  color="#ccc", fontsize=10)
    ax3.set_xlabel("X cells", color="#888")
    ax3.set_ylabel("Z cells (forward)", color="#888")
    ax3.tick_params(colors="#888")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Saved -> {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 11.  Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run(source: FrameSource, camera: Camera,
        skip: int = 1,
        max_frames: int = 5000,
        show_preview: bool = True):

    pipeline    = VOPipeline(camera)
    conf_mapper = ConfidenceMapper()
    heatmap     = MotionHeatmap()
    viz         = Visualizer() if show_preview else None

    # bootstrap
    img0 = source.read()
    if img0 is None:
        sys.exit("[ERROR] Source is empty.")

    img1 = source.read()
    while img1 is not None and not pipeline.bootstrap(img0, img1):
        img0 = img1
        img1 = source.read()

    if img1 is None:
        sys.exit("[ERROR] Could not bootstrap - too few good frames.")

    if viz:
        viz.update_traj(pipeline.pose.t, ConfidenceMapper.COLOR_GREEN)

    heatmap.update(pipeline.pose.t)

    # main loop
    t_start   = time.perf_counter()
    frame_idx = 0

    while frame_idx < max_frames:
        img_next = None
        for _ in range(skip):
            img_next = source.read()
            if img_next is None:
                break

        if img_next is None:
            print("[INFO] End of source.")
            break

        pair = pipeline.process(img_next, conf_mapper, heatmap)

        if pipeline.failed:
            print("[ERROR] Too many consecutive tracking failures - aborting.")
            break

        if pair is not None:
            if viz:
                viz.update_traj(pipeline.pose.t,
                                ConfidenceMapper._conf_to_color(pair.confidence))
                if frame_idx % DISPLAY_EVERY == 0:
                    viz.show(pair, heatmap)
                if (cv.waitKey(1) & 0xFF) == ord("q"):
                    print("[INFO] User quit.")
                    break

            if frame_idx % STATS_EVERY == 0:
                s   = pipeline.stats
                fps = (frame_idx + 1) / max(time.perf_counter() - t_start, 1e-6)
                pos = s["pos"]
                print(
                    f"  Frame {s['frame']:5d} | "
                    f"accepted={s['accepted']:5d} | "
                    f"cloud={s['cloud']:6d} | "
                    f"conf={conf_mapper.running_confidence:.2f} | "
                    f"zones={heatmap.high_traffic_cells:4d} | "
                    f"pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}) | "
                    f"{fps:.1f} fps"
                )

        frame_idx += 1

    source.release()
    if viz:
        cv.destroyAllWindows()

    traj_list = list(pipeline.traj)
    if len(traj_list) > 2:
        save_plot(traj_list, list(pipeline.cloud), pipeline, heatmap)
    else:
        print("[WARN] Too few frames for a plot.")

    s = pipeline.stats
    mean_conf = np.mean(pipeline.confidence_log) if pipeline.confidence_log else 0.0
    print(
        f"\n[DONE] {s['frame']} frames | {s['accepted']} accepted | "
        f"{s['cloud']} cloud pts | "
        f"mean conf={mean_conf:.2%} | "
        f"high-traffic zones={heatmap.high_traffic_cells}"
    )

    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
# 12.  CLI (datasets, videos, webcam, phone)
# ─────────────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Monocular VO with drift-aware confidence + motion heatmap",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # source
    p.add_argument("--images", metavar="FOLDER", help="Image folder (dataset mode)")
    p.add_argument("--video",  metavar="FILE",   help="Video file")
    p.add_argument("--source", choices=["webcam", "phone"], default="webcam",
                   help="Live source when --images/--video are not given "
                        "(default: webcam)")
    p.add_argument("--device",     type=int, default=0,
                   help="Webcam device index (default 0)")
    p.add_argument("--phone_ip",   default="192.168.1.100")
    p.add_argument("--phone_port", type=int, default=8080)
    p.add_argument("--phone_app",
                   choices=["ipwebcam", "droidcam", "camo", "generic"],
                   default="ipwebcam")
    p.add_argument("--phone_url",  default=None,
                   help="Full stream URL (overrides --phone_app/ip/port)")

    # resolution
    p.add_argument("--width",  "--out_w", dest="width",  type=int, default=640)
    p.add_argument("--height", "--out_h", dest="height", type=int, default=480)

    # calibration
    cal = p.add_mutually_exclusive_group()
    cal.add_argument("--calibrate",  action="store_true",
                     help="Run interactive checkerboard calibration first")
    cal.add_argument("--calib_file", default=None,
                     help="TUM-format camera.txt")
    cal.add_argument("--calib",      choices=list(PRESETS.keys()),
                     help="Named intrinsic preset (fr1 / fr2 / fr3)")
    p.add_argument("--hfov", type=float, default=70.0,
                   help="Horizontal FOV (deg) used when no calibration is given")
    p.add_argument("--fx", type=float, default=None)
    p.add_argument("--fy", type=float, default=None)
    p.add_argument("--cx", type=float, default=None)
    p.add_argument("--cy", type=float, default=None)

    p.add_argument("--board_w",   type=int,   default=9,  help="Checkerboard inner cols")
    p.add_argument("--board_h",   type=int,   default=6,  help="Checkerboard inner rows")
    p.add_argument("--square_mm", type=float, default=25.0, help="Square size in mm")
    p.add_argument("--calib_out", default="live_cam.txt",
                   help="Where --calibrate saves the result")

    # VO options
    p.add_argument("--skip",       type=int, default=1,
                   help="Process every Nth frame (2-3 for fisheye / slow hardware)")
    p.add_argument("--max_frames", type=int, default=None,
                   help="Default: 5000 for files, unlimited for live sources")
    p.add_argument("--no_preview", action="store_true",
                   help="Headless - just save vo_result.png")
    return p


def _build_source(args, out_size) -> FrameSource:
    if args.images:
        return ImageFolderSource(args.images, out_size)
    if args.video:
        return VideoSource(args.video, out_size)
    if args.source == "webcam":
        return LiveWebcamSource(device_index=args.device, out_size=out_size)
    if args.phone_url:
        return IPCameraSource(args.phone_url, out_size)
    return IPCameraSource.from_parts(ip=args.phone_ip, port=args.phone_port,
                                     app=args.phone_app, out_size=out_size)


def main():
    args = _build_parser().parse_args()
    if args.images and args.video:
        sys.exit("[ERROR] Use only one of --images / --video.")

    out_size = (args.width, args.height)
    is_live  = not (args.images or args.video)

    if args.calibrate and not is_live:
        sys.exit("[ERROR] --calibrate needs a live source (webcam / phone).")

    # camera intrinsics
    if args.calibrate:
        src = _build_source(args, out_size)
        helper = CalibrationHelper(
            source=src,
            board_shape=(args.board_w, args.board_h),
            square_mm=args.square_mm,
            out_file=args.calib_out,
        )
        cam = helper.run()
        if cam is None:
            src.release()
            sys.exit("[CALIB] Calibration cancelled.")
        print("[CALIB] Calibration done. Launching VO...\n")
    else:
        if args.calib_file:
            cam = Camera.from_tum_file(args.calib_file)
            out_size = cam.out_size
        elif args.calib:
            cam = Camera.from_preset(args.calib, out_size)
        elif None not in (args.fx, args.fy, args.cx, args.cy):
            cam = Camera.from_params(args.fx, args.fy, args.cx, args.cy, out_size)
        elif is_live:
            cam = Camera.from_fov(out_size[0], out_size[1], args.hfov)
        else:
            # dataset default (same as the original visual_odometry.py CLI)
            cam = Camera.from_params(342.86, 321.39, 315.68, 240.20, out_size)
        src = _build_source(args, out_size)

    max_frames = args.max_frames if args.max_frames is not None \
        else (99999 if is_live else 5000)

    run(source       = src,
        camera       = cam,
        skip         = args.skip,
        max_frames   = max_frames,
        show_preview = not args.no_preview)


if __name__ == "__main__":
    main()
