r"""
Fine-tune WASB's basketball model on your own labelled clips.

    python finetune.py --repo . --weights pretrained_weights\wasb_basketball_best.pth.tar --data my_clips

--data folder holds your videos + the .csv files made by label_tool.py (same name, e.g. shots1.mp4 + shots1.csv).
Writes pretrained_weights\wasb_mine.pth.tar (best epoch), which you then pass to live_shot_tracker.py --weights.

Matches the WASB setup: HRNet, 3 frames in -> 3 heatmaps out at 512x288, binary-ish disc targets
(radius 2.5px), weighted BCE (focal-style) loss, and the same "within 4px" accuracy check as their eval.
"""
import argparse
import csv
import glob
import os
import random
import sys
import time

import cv2
import numpy as np

INP_W, INP_H = 512, 288
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV")


# --------------------------------------------------------------------------- data
def load_labels(path):
    labels = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            labels[int(r["frame"])] = (int(r["visible"]), float(r["x"]), float(r["y"]))
    return labels


def load_clip(vpath, labels):
    """Read only the labelled frames, resized to 512x288 (uint8). Returns dict frame->(img, vis, x, y)."""
    cap = cv2.VideoCapture(vpath)
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    sx, sy = INP_W / W, INP_H / H
    out, i, want = {}, 0, set(labels)
    last = max(labels)
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            v, x, y = labels[i]
            img = cv2.resize(f, (INP_W, INP_H), interpolation=cv2.INTER_AREA)
            out[i] = (img, v, x * sx if v else -1.0, y * sy if v else -1.0)
        i += 1
    return out


def build_samples(clip):
    """Every frame t whose t-2, t-1, t are all labelled -> one training sample."""
    return [t for t in sorted(clip) if t - 1 in clip and t - 2 in clip]


def gen_heatmap(cx, cy, r=2.5, min_value=0.6):
    """Same target as the WASB repo (utils/heatmap.py)."""
    hm = np.zeros((INP_H, INP_W), np.float32)
    if cx < 0 or cy < 0:
        return hm
    x, y = np.meshgrid(np.arange(1, INP_W + 1), np.arange(1, INP_H + 1))
    d2 = (y - (cy + 1)) ** 2 + (x - (cx + 1)) ** 2
    hm = np.exp(-d2 / r ** 2) / np.exp(-1.0) * min_value
    hm[hm < 0.5] = 0
    hm[hm > 1] = 1
    return hm.astype(np.float32)


def make_item(clip, t, augment):
    frames = [clip[k] for k in (t - 2, t - 1, t)]
    imgs = [f[0] for f in frames]
    pts = [(f[2], f[3]) for f in frames]
    if augment:
        if random.random() < 0.5:  # horizontal flip
            imgs = [im[:, ::-1] for im in imgs]
            pts = [(INP_W - 1 - x if x >= 0 else -1.0, y) for x, y in pts]
        # same brightness/contrast change on all 3 frames (keeps motion cues intact)
        a, b = random.uniform(0.7, 1.3), random.uniform(-30, 30)
        imgs = [np.clip(im.astype(np.float32) * a + b, 0, 255) for im in imgs]
    x = np.concatenate([((cv2.cvtColor(np.ascontiguousarray(im).astype(np.uint8), cv2.COLOR_BGR2RGB)
                          .astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1) for im in imgs], 0)
    y = np.stack([gen_heatmap(px, py) for px, py in pts], 0)
    vis_last, (lx, ly) = frames[-1][1], pts[-1]
    return x, y, vis_last, lx, ly


def batches(clips, items, bs, augment, shuffle):
    items = list(items)
    if shuffle:
        random.shuffle(items)
    for i in range(0, len(items), bs):
        chunk = [make_item(clips[c], t, augment) for c, t in items[i:i + bs]]
        yield (np.stack([c[0] for c in chunk]), np.stack([c[1] for c in chunk]),
               [c[2:] for c in chunk])


# --------------------------------------------------------------------------- loss / metric
def wbce_loss(logits, target, torch):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    loss = (1 - p) ** 2 * target * torch.log(p) + p ** 2 * (1 - target) * torch.log(1 - p)
    return -loss.mean()


def score_preds(hms, metas, thresh=0.5, dist=4.0):
    """hms: (B,H,W) heatmaps for the newest frame. Returns TP, FP, FN, TN like WASB's eval."""
    tp = fp = fn = tn = 0
    for hm, (vis, gx, gy) in zip(hms, metas):
        if hm.max() > thresh:
            n, lab = cv2.connectedComponents((hm > thresh).astype(np.uint8))
            best, bxy = -1, None
            for m in range(1, n):
                ys, xs = np.where(lab == m)
                w = hm[ys, xs]
                if w.sum() > best:
                    best, bxy = w.sum(), ((xs * w).sum() / w.sum(), (ys * w).sum() / w.sum())
            if vis and np.hypot(bxy[0] - gx, bxy[1] - gy) <= dist:
                tp += 1
            else:
                fp += 1
                fn += int(vis)
        else:
            fn += int(vis)
            tn += int(not vis)
    return tp, fp, fn, tn


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True, help="starting weights (the WASB basketball model)")
    ap.add_argument("--data", required=True, help="folder with videos + label csvs")
    ap.add_argument("--out", default="pretrained_weights/wasb_mine.pth.tar")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val", type=float, default=0.15, help="fraction of each clip (its end) kept for testing")
    args = ap.parse_args()

    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, os.path.join(args.repo, "src"))
    from models import HRNet

    random.seed(0)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")

    # ---- data
    clips, train_items, val_items = {}, [], []
    for v in sorted(glob.glob(os.path.join(args.data, "*"))):
        if not v.endswith(VIDEO_EXT):
            continue
        c = os.path.splitext(v)[0] + ".csv"
        if not os.path.exists(c):
            print(f"  skip {os.path.basename(v)} (no labels)")
            continue
        labels = load_labels(c)
        if len(labels) < 3:
            continue
        clip = load_clip(v, labels)
        samples = build_samples(clip)
        cut = int(len(samples) * (1 - args.val))
        name = os.path.basename(v)
        clips[name] = clip
        train_items += [(name, t) for t in samples[:cut]]
        val_items += [(name, t) for t in samples[cut:]]
        n_ball = sum(1 for f in clip.values() if f[1])
        print(f"  {name}: {len(clip)} labelled frames ({n_ball} with ball) -> {len(samples)} samples")
    if not train_items or not val_items:
        sys.exit("not enough labelled data - need runs of 3+ consecutive labelled frames")
    print(f"train {len(train_items)} / val {len(val_items)} samples")

    # ---- model
    model = HRNet(OmegaConf.load(os.path.join(args.repo, "src/configs/model/wasb.yaml")))
    ck = torch.load(args.weights, map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in ck.get("model_state_dict", ck).items()}
    model.load_state_dict(sd)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * ((len(train_items) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.1)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def evaluate():
        model.eval()
        tot = np.zeros(4, int)
        with torch.no_grad():
            for x, _, metas in batches(clips, val_items, args.batch, False, False):
                with torch.autocast(dev, enabled=use_amp):
                    out = model(torch.from_numpy(x).to(dev))[0]
                hms = torch.sigmoid(out[:, -1].float()).cpu().numpy()
                tot += score_preds(hms, metas)
        tp, fp, fn, tn = tot
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        acc = (tp + tn) / max(tot.sum(), 1)
        return f1, prec, rec, acc

    f1, p, r, a = evaluate()
    print(f"\nBEFORE fine-tuning: F1 {f1:.3f}  precision {p:.3f}  recall {r:.3f}  accuracy {a:.3f}\n")
    best = f1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y, _ in batches(clips, train_items, args.batch, True, True):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            with torch.autocast(dev, enabled=use_amp):
                out = model(x)[0]
            loss = wbce_loss(out.float(), y, torch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        f1, p, r, a = evaluate()
        tag = ""
        if f1 > best:
            best = f1
            torch.save({"model_state_dict": model.state_dict()}, args.out)
            tag = "  <- saved"
        print(f"epoch {ep:3d}/{args.epochs}  loss {np.mean(losses):.4f}  F1 {f1:.3f}  "
              f"prec {p:.3f}  rec {r:.3f}  ({time.time() - t0:.0f}s){tag}")

    if os.path.exists(args.out):
        print(f"\nbest F1 {best:.3f} -> {args.out}")
    else:
        print("\nfine-tuning never beat the original model on your val frames - label more data / check labels")


if __name__ == "__main__":
    main()
