r"""
Quick ball-labelling tool for fine-tuning WASB on your own footage.

    python label_tool.py my_clips\shots1.mp4

Saves my_clips\shots1.csv (frame,visible,x,y) after every click, so you can quit and resume any time.

Controls
    left click  = ball is HERE        -> saves, jumps to next frame
    n / space   = NO ball visible     -> saves, jumps to next frame
    d / a       = next / previous frame (no label)
    w / s       = jump forward / back 30 frames (skip boring bits)
    u           = remove label on this frame
    q / Esc     = save and quit

Tips: click the CENTRE of the ball, even if it's blurry (centre of the streak).
Label runs of consecutive frames (e.g. a whole shot from release to landing) - training
needs 3 labelled frames in a row. Unlabelled frames are simply ignored.
"""
import csv
import os
import sys
from collections import OrderedDict

import cv2

MAX_W = 1280  # display width


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos = -1
        self.cache = OrderedDict()

    def get(self, i):
        if i in self.cache:
            return self.cache[i]
        if i != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = self.cap.read()
        self.pos = i
        if not ok:
            return None
        self.cache[i] = f
        if len(self.cache) > 120:
            self.cache.popitem(last=False)
        return f


def load(path):
    labels = {}
    if os.path.exists(path):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                labels[int(r["frame"])] = (int(r["visible"]), float(r["x"]), float(r["y"]))
    return labels


def save(path, labels):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "visible", "x", "y"])
        for k in sorted(labels):
            v, x, y = labels[k]
            w.writerow([k, v, f"{x:.1f}", f"{y:.1f}"])
    os.replace(tmp, path)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python label_tool.py video.mp4")
    vpath = sys.argv[1]
    cpath = os.path.splitext(vpath)[0] + ".csv"
    vid = Video(vpath)
    if vid.n <= 0:
        sys.exit(f"can't open {vpath}")
    labels = load(cpath)
    i = max(labels) + 1 if labels else 0  # resume after last label
    i = min(i, vid.n - 1)

    first = vid.get(0)
    scale = min(1.0, MAX_W / first.shape[1])
    click = {"pt": None}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            click["pt"] = (x / scale, y / scale)

    win = "label - click ball | n=no ball | a/d step | w/s jump 30 | u undo | q quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        f = vid.get(i)
        if f is None:
            i = max(i - 1, 0)
            continue
        vis = cv2.resize(f, None, fx=scale, fy=scale) if scale != 1 else f.copy()
        # previous labels as a fading trail, to help you follow the ball
        for k in range(i - 5, i):
            if k in labels and labels[k][0]:
                cv2.circle(vis, (int(labels[k][1] * scale), int(labels[k][2] * scale)), 4, (0, 165, 255), -1)
        if i in labels:
            v, x, y = labels[i]
            if v:
                cv2.circle(vis, (int(x * scale), int(y * scale)), 10, (0, 255, 0), 2)
            else:
                cv2.putText(vis, "NO BALL", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        n_vis = sum(1 for v in labels.values() if v[0])
        cv2.putText(vis, f"frame {i}/{vid.n - 1}   labelled {len(labels)} ({n_vis} with ball)",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(win, vis)

        k = cv2.waitKey(20) & 0xFF
        if click["pt"] is not None:
            labels[i] = (1, *click["pt"])
            click["pt"] = None
            save(cpath, labels)
            i = min(i + 1, vid.n - 1)
        elif k in (ord("n"), ord(" ")):
            labels[i] = (0, -1.0, -1.0)
            save(cpath, labels)
            i = min(i + 1, vid.n - 1)
        elif k == ord("d"):
            i = min(i + 1, vid.n - 1)
        elif k == ord("a"):
            i = max(i - 1, 0)
        elif k == ord("w"):
            i = min(i + 30, vid.n - 1)
        elif k == ord("s"):
            i = max(i - 30, 0)
        elif k == ord("u"):
            labels.pop(i, None)
            save(cpath, labels)
        elif k in (ord("q"), 27):
            break

    save(cpath, labels)
    cv2.destroyAllWindows()
    print(f"saved {len(labels)} labels to {cpath}")


if __name__ == "__main__":
    main()
