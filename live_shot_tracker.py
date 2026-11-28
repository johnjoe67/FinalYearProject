"""
Live basketball tracker + make/miss detector on top of WASB (nttcom/WASB-SBDT).

Usage (from anywhere):
    python live_shot_tracker.py --repo /path/to/WASB-SBDT \
        --weights /path/to/WASB-SBDT/pretrained_weights/wasb_basketball_best.pth.tar \
        --source 0            # webcam index, or a video file path

Setup on start: the first frame freezes; click the LEFT edge of the rim, then the
RIGHT edge of the rim (front of the hoop). Press any key to start.
Keys while running: q = quit, r = re-pick rim, c = reset counters.

Assumes a fixed camera (tripod) roughly side-on / behind the shooter, hoop in view.
"""
import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

INP_W, INP_H = 512, 288
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- model
class WASBDetector:
    """Wraps WASB's HRNet: feed the last 3 frames, get ball candidates for the newest one."""

    def __init__(self, repo, weights, device=None, thresh=0.5):
        import torch
        from omegaconf import OmegaConf

        sys.path.insert(0, f"{repo}/src")
        from models import HRNet  # noqa: E402  (from the WASB repo)

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = OmegaConf.load(f"{repo}/src/configs/model/wasb.yaml")  # HRNet needs DictConfig (attr access)
        self.model = HRNet(cfg)
        ckpt = torch.load(weights, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.device == "cuda":
            self.model.half()
            torch.backends.cudnn.benchmark = True  # picks the fastest conv kernels for this input size
        self.mean = torch.tensor(MEAN, device=self.device).view(3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(3, 1, 1)
        self.cache = deque(maxlen=3)  # preprocessed frames already on the GPU
        self.thresh = thresh
        self.ms = 0.0

    def _prep(self, frame_bgr):
        # resize on CPU (small upload), normalise on GPU
        img = cv2.resize(frame_bgr, (INP_W, INP_H), interpolation=cv2.INTER_AREA)
        t = self.torch.from_numpy(img).to(self.device, non_blocking=True)
        t = t[..., [2, 1, 0]].permute(2, 0, 1).float() / 255.0  # BGR->RGB, CHW
        return ((t - self.mean) / self.std).to(self.dtype)

    def __call__(self, frame_bgr):
        """Push the newest frame; returns (x, y, score) candidates for it in camera pixel coords.
        Each frame is preprocessed once and reused for the next two calls."""
        torch = self.torch
        t0 = time.time()
        h, w = frame_bgr.shape[:2]
        p = self._prep(frame_bgr)
        if not self.cache:
            self.cache.extend([p, p])
        self.cache.append(p)
        x = torch.cat(list(self.cache), dim=0)[None]  # 1x9xHxW
        with torch.no_grad():
            hm = self.model(x)[0][0, -1].float().sigmoid().cpu().numpy()  # newest frame's heatmap
        self.ms = 0.9 * self.ms + 0.1 * (time.time() - t0) * 1000
        return heatmap_to_dets(hm, self.thresh, sx=w / INP_W, sy=h / INP_H)


class LatestFrameReader:
    """Reads the camera in a background thread and always hands back the newest frame,
    so slow processing never builds up lag. Also measures the camera's real fps."""

    def __init__(self, cap):
        import threading
        self.cap, self.frame, self.ok, self.new = cap, None, True, False
        self.cam_fps, self._t = 0.0, time.time()
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            now = time.time()
            with self.cond:
                self.ok = ok
                if ok:
                    self.frame, self.new = f, True
                    self.cam_fps = 0.9 * self.cam_fps + 0.1 / max(now - self._t, 1e-6)
                    self._t = now
                self.cond.notify()

    def read(self):
        with self.cond:
            while self.ok and not self.new:
                self.cond.wait(1.0)
            self.new = False
            return self.ok, self.frame


def heatmap_to_dets(hm, thresh, sx=1.0, sy=1.0):
    """Same idea as WASB's 'concomp' postprocessor: blobs above thresh, weighted centroid."""
    if hm.max() <= thresh:
        return []
    n, labels = cv2.connectedComponents((hm > thresh).astype(np.uint8))
    dets = []
    for m in range(1, n):
        ys, xs = np.where(labels == m)
        ws = hm[ys, xs]
        dets.append(((xs * ws).sum() / ws.sum() * sx, (ys * ws).sum() / ws.sum() * sy, float(ws.sum())))
    return dets


# --------------------------------------------------------------------------- tracker
class BallTracker:
    """WASB's online tracker, plus the constant-acceleration prediction they left switched off."""

    def __init__(self, max_disp=150, max_missing=8):
        self.max_disp = max_disp
        self.max_missing = max_missing
        self.hist = deque(maxlen=3)  # last confirmed positions
        self.missing = 0

    def predict(self):
        if len(self.hist) < 3:
            return self.hist[-1] if self.hist else None
        p3, p2, p1 = (np.array(p) for p in self.hist)
        acc = (p1 - p2) - (p2 - p3)
        return tuple(p1 + (p1 - p2) + acc)

    def update(self, dets):
        pred = self.predict() if self.missing <= self.max_missing else None
        best, best_s = None, -np.inf
        for x, y, s in dets:
            if pred is not None:
                d = np.hypot(x - pred[0], y - pred[1])
                if d > self.max_disp * (1 + self.missing):
                    continue
                s = s - 0.05 * d  # prefer candidates near the predicted position
            if s > best_s:
                best, best_s = (x, y), s
        if best is None:
            self.missing += 1
            if self.missing > self.max_missing:
                self.hist.clear()
            return None
        self.missing = 0
        self.hist.append(best)
        return best


# --------------------------------------------------------------------------- make / miss
class ShotDetector:
    """
    Rim = horizontal segment (x1..x2 at y=rim_y) in image coords.
    A shot 'arms' when the ball is seen above the rim near the hoop.
    MAKE: the ball's path crosses the rim line going DOWN, between the rim edges
          (crossing point is interpolated, so it works even if the net hides the ball).
    MISS: armed, then the ball drops below the rim outside the edges, or leaves the
          hoop area / vanishes for too long without a make.
    """

    def __init__(self, rim, near_x=2.5, above_px=None, timeout=45):
        (x1, y1), (x2, y2) = sorted(rim)
        self.x1, self.x2 = x1, x2
        self.rim_y = (y1 + y2) / 2
        self.rim_w = max(x2 - x1, 1)
        self.near_x = near_x  # how far left/right of the rim (in rim widths) counts as "near"
        self.above_px = above_px or 4 * self.rim_w  # how high above the rim counts
        self.timeout = timeout
        self.makes = self.attempts = 0
        self.reset()

    def reset(self):
        self.armed = False
        self.last_above = None  # last ball position above rim line
        self.frames_since = 0

    def _near_hoop(self, x, y):
        cx = (self.x1 + self.x2) / 2
        return abs(x - cx) < self.near_x * self.rim_w and self.rim_y - self.above_px < y < self.rim_y + 2 * self.rim_w

    def update(self, ball):
        """ball: (x, y) or None. Returns 'make', 'miss' or None."""
        if self.armed:
            self.frames_since += 1

        if ball is not None:
            x, y = ball
            if y < self.rim_y and self._near_hoop(x, y):
                self.armed = True
                self.last_above = (x, y)
                self.frames_since = 0
                return None
            if self.armed and y >= self.rim_y and self.last_above is not None:
                ax, ay = self.last_above
                t = (self.rim_y - ay) / max(y - ay, 1e-6)
                cross_x = ax + t * (x - ax)  # where the path crossed the rim line
                margin = 0.1 * self.rim_w     # small tolerance
                result = "make" if self.x1 - margin <= cross_x <= self.x2 + margin else "miss"
                return self._finish(result)

        if self.armed and self.frames_since > self.timeout:
            return self._finish("miss")
        return None

    def _finish(self, result):
        self.attempts += 1
        self.makes += result == "make"
        self.reset()
        return result


# --------------------------------------------------------------------------- rim tracking
class RimTracker:
    """Follows the hoop when the camera moves, via template matching around the last position.
    Returns (dx, dy): how far the rim has moved from where you clicked it.
    Made steady on purpose: strict match score, max jump per frame, smoothing and a dead zone,
    and the template is rim + backboard (not the net, which swings when the ball goes through)."""

    def __init__(self, frame, rim, enabled=True, search=0.6, min_score=0.7,
                 max_jump=0.25, deadband=2.0, smooth=0.3):
        (x1, y1), (x2, y2) = sorted(rim)
        w = max(x2 - x1, 10)
        ry = (y1 + y2) / 2
        H, W = frame.shape[:2]
        self.x0, self.y0 = int(max(x1 - 0.4 * w, 0)), int(max(ry - 1.0 * w, 0))
        xe, ye = int(min(x2 + 0.4 * w, W)), int(min(ry + 0.25 * w, H))
        self.tmpl = self._gray(frame)[self.y0:ye, self.x0:xe]
        self.pad = max(int(search * w), 8)
        self.max_jump = max_jump * w
        self.enabled, self.min_score = enabled, min_score
        self.deadband, self.smooth = deadband, smooth
        self.dx = self.dy = 0.0
        self.score = 1.0

    @staticmethod
    def _gray(frame):
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)  # less noise jitter

    def update(self, frame):
        if not self.enabled:
            return 0.0, 0.0
        gray = self._gray(frame)
        th, tw = self.tmpl.shape
        H, W = gray.shape
        cx, cy = int(round(self.x0 + self.dx)), int(round(self.y0 + self.dy))
        sx0, sy0 = max(cx - self.pad, 0), max(cy - self.pad, 0)
        sx1, sy1 = min(cx + tw + self.pad, W), min(cy + th + self.pad, H)
        win = gray[sy0:sy1, sx0:sx1]
        if win.shape[0] < th or win.shape[1] < tw:
            return self.dx, self.dy
        res = cv2.matchTemplate(win, self.tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        self.score = score
        nx, ny = sx0 + mx - self.x0, sy0 + my - self.y0
        jump = np.hypot(nx - self.dx, ny - self.dy)
        # ignore weak matches (ball/hands/players in front) and sudden big jumps (matched something else)
        if score >= self.min_score and jump <= self.max_jump and jump > self.deadband:
            self.dx += self.smooth * (nx - self.dx)
            self.dy += self.smooth * (ny - self.dy)
        return self.dx, self.dy


class AutoRim:
    """Finds the hoop in every frame with a YOLO hoop detector, so it copes with broadcast footage
    (camera cuts, pans, zooms, both ends of the court). Returns the rim line or None if no hoop."""

    def __init__(self, model_path, conf=0.4, hold=6, smooth=0.4):
        from ultralytics import YOLO
        self.m = YOLO(model_path)
        ids = [k for k, v in self.m.names.items() if "hoop" in v.lower() or "rim" in v.lower()]
        self.cls = ids or None
        self.conf, self.hold, self.smooth = conf, hold, smooth
        self.box, self.missing, self.score = None, 0, 0.0

    def update(self, frame, cut=False):
        if cut:
            self.box = None
        r = self.m(frame, verbose=False, conf=self.conf, classes=self.cls)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        pick = None
        if len(boxes):
            if self.box is not None:  # stick with the same hoop if it's still there
                c0 = (self.box[:2] + self.box[2:]) / 2
                w0 = self.box[2] - self.box[0]
                d = np.hypot(*((boxes[:, :2] + boxes[:, 2:]) / 2 - c0).T)
                j = int(np.argmin(d))
                pick = j if d[j] < 1.5 * w0 else None
            if pick is None:
                pick = int(np.argmax(confs))
        if pick is not None:
            b = boxes[pick].astype(np.float32)
            jump = self.box is None or np.abs(b - self.box).max() > 0.5 * (b[2] - b[0])
            self.box = b if jump else self.box + self.smooth * (b - self.box)
            self.missing, self.score = 0, float(confs[pick])
        else:
            self.missing += 1
            if self.missing > self.hold:
                self.box = None
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        w, h = x2 - x1, y2 - y1
        ry = y1 + 0.12 * h  # box = rim + net; the rim sits at the top
        return ((x1 + 0.1 * w, ry), (x2 - 0.1 * w, ry))


class CutDetector:
    """Spots camera cuts (big jump in colour histogram between frames)."""

    def __init__(self, thresh=0.5):
        self.prev, self.thresh = None, thresh

    def __call__(self, frame):
        s = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([s], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        cut = self.prev is not None and cv2.compareHist(self.prev, h, cv2.HISTCMP_BHATTACHARYYA) > self.thresh
        self.prev = h
        return cut


def to_hoop(ball, rim):
    """Ball position in 'rim widths' relative to the rim centre, so the shot logic works
    whatever the hoop's size/position on screen."""
    if ball is None or rim is None:
        return None
    (x1, y1), (x2, y2) = sorted(rim)
    w = max(x2 - x1, 1.0)
    return ((ball[0] - (x1 + x2) / 2) / w, (ball[1] - (y1 + y2) / 2) / w)


UNIT_RIM = [(-0.5, 0.0), (0.5, 0.0)]


def roi_box(shape, rim, dx, dy, zoom):
    """Fixed-size 16:9 box around the hoop (rim at ~60% height, so there's room for the arc above).
    Size never changes, so the model's 3-frame input stays consistent."""
    H, W = shape[:2]
    (x1, y1), (x2, y2) = sorted(rim)
    bw = int(min(zoom * max(x2 - x1, 10), W))
    bh = int(min(bw * 9 / 16, H))
    bw = int(min(bw, bh * 16 / 9)) if bh == H else bw
    cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
    bx = int(np.clip(cx - bw / 2, 0, W - bw))
    by = int(np.clip(cy - 0.6 * bh, 0, H - bh))
    return bx, by, bw, bh


# --------------------------------------------------------------------------- UI
def pick_rim(frame):
    pts, win = [], "Click rim LEFT edge, then RIGHT edge (any key to confirm)"
    vis = frame.copy()

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
            cv2.circle(vis, (x, y), 5, (0, 255, 255), -1)
            if len(pts) == 2:
                cv2.line(vis, pts[0], pts[1], (0, 255, 255), 2)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, cb)
    while True:
        cv2.imshow(win, vis)
        if cv2.waitKey(20) != -1 and len(pts) == 2:
            break
    cv2.destroyWindow(win)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to WASB-SBDT checkout")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default="0", help="webcam index or video path")
    ap.add_argument("--thresh", type=float, default=0.5, help="lower (e.g. 0.3) = finds more balls, more false hits")
    ap.add_argument("--zoom", type=float, default=0,
                    help="only look at a box this many rim-widths wide around the hoop (e.g. 8). Ball appears bigger to the model")
    ap.add_argument("--fixed-rim", action="store_true", help="camera is on a stand: don't track the rim")
    ap.add_argument("--auto-rim", action="store_true",
                    help="find the hoop automatically every frame (for TV footage with camera cuts)")
    ap.add_argument("--hoop-model", default="hoop_best.pt", help="YOLO hoop model used by --auto-rim")
    ap.add_argument("--no-window", action="store_true", help="don't show a window (just --save)")
    ap.add_argument("--save", default=None, help="optional output video path")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    if not ok:
        sys.exit("can't read from source")

    det = WASBDetector(args.repo, args.weights, thresh=args.thresh)
    print(f"running on {det.device}")

    # live preview until SPACE, so we don't pick the rim on a black/loading first frame
    is_file = not str(src).isdigit() and not str(src).startswith("http")
    if not is_file and not args.auto_rim:
        prev = "Preview - press SPACE when the hoop is in view"
        while True:
            ok, f = cap.read()
            if ok:
                frame = f
                cv2.imshow(prev, frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                break
            if k == ord("q"):
                sys.exit()
        cv2.destroyWindow(prev)
    if args.auto_rim:
        auto, cuts, rim0, rimtrk = AutoRim(args.hoop_model), CutDetector(), None, None
    else:
        rim0 = pick_rim(frame)
        rimtrk = RimTracker(frame, rim0, enabled=not args.fixed_rim)
    tracker, shots = BallTracker(), ShotDetector(UNIT_RIM)
    reader = cap if is_file else LatestFrameReader(cap)
    trail = deque(maxlen=30)
    flash, flash_until = None, 0
    writer = None
    if args.save:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))

    t_prev, fps = time.time(), 0.0
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        frame = frame.copy()

        # where is the rim this frame?
        if args.auto_rim:
            cut = cuts(frame)
            rim = auto.update(frame, cut)
            rim_ok = rim is not None
            if cut:  # new camera angle: forget the old ball path and any shot in progress
                tracker, trail = BallTracker(), deque(maxlen=30)
                shots.reset()
                det.cache.clear()
        else:
            dx, dy = rimtrk.update(frame)
            rim = ((rim0[0][0] + dx, rim0[0][1] + dy), (rim0[1][0] + dx, rim0[1][1] + dy))
            rim_ok = rimtrk.score >= rimtrk.min_score

        if args.zoom and rim is not None:
            bx, by, bw, bh = roi_box(frame.shape, rim, 0, 0, args.zoom)
            dets = [(x + bx, y + by, s) for x, y, s in det(frame[by:by + bh, bx:bx + bw])]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 255, 0), 1)
        else:
            dets = det(frame)
        ball = tracker.update(dets)
        result = shots.update(to_hoop(ball, rim))
        if result:
            flash, flash_until = result.upper(), time.time() + 1.5
            print(f"{result.upper()}  ({shots.makes}/{shots.attempts})")

        # draw
        trail.append(ball)
        for p in trail:
            if p is not None:
                cv2.circle(frame, (int(p[0]), int(p[1])), 3, (0, 165, 255), -1)
        if ball is not None:
            cv2.circle(frame, (int(ball[0]), int(ball[1])), 10, (0, 0, 255), 2)
        if rim is not None:
            rim_col = (0, 255, 255) if rim_ok else (0, 0, 255)  # red = rim lost
            cv2.line(frame, tuple(map(int, rim[0])), tuple(map(int, rim[1])), rim_col, 2)
        now = time.time()
        fps, t_prev = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6), now
        cv2.putText(frame, f"{shots.makes}/{shots.attempts}  {fps:.0f} fps", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cam = f"camera {reader.cam_fps:.0f} fps | " if not is_file else ""
        cv2.putText(frame, f"{cam}model {det.ms:.0f} ms | {frame.shape[1]}x{frame.shape[0]}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if flash and now < flash_until:
            col = (0, 200, 0) if flash == "MAKE" else (0, 0, 220)
            cv2.putText(frame, flash, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, col, 4)

        if writer:
            writer.write(frame)
        if not args.no_window:
            cv2.imshow("WASB shot tracker", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r") and not args.auto_rim:
                rim0 = pick_rim(frame)
                rimtrk = RimTracker(frame, rim0, enabled=not args.fixed_rim)
                tracker, shots = BallTracker(), ShotDetector(UNIT_RIM)
            if k == ord("c"):
                shots.makes = shots.attempts = 0

    print(f"final: {shots.makes} makes / {shots.attempts} attempts")
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
