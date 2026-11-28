# AI Basketball Shot Tracker

Automatic make/miss detection for basketball shots from a single phone camera.
Final year project by **Arturas**, Software Design with AI for Cloud Computing, TUS Athlone.

The tracker finds the ball in every frame, finds the rim, and decides whether each shot was a **make** or a **miss**, drawing a live count, a ball trail and the rim line onto the video.

> **Status:** works on videos recorded on a phone. Running live from a phone camera (via DroidCam) is in progress.


```
Video / camera ─► OpenCV frames ─► WASB (ball) ─► tracker ─► make/miss logic ─► output video
                                └► YOLOv8 or a click (rim) ─┘
```

1. **Ball:** [WASB](https://github.com/nttcom/WASB-SBDT) (an HRNet model from a BMVC 2023 paper) looks at 3 frames at a time and outputs a heatmap of where the ball is.
2. **Tracking:** an online tracker picks the most likely ball each frame, using its predicted position from velocity and acceleration.
3. **Rim:** either you click the rim once (fixed camera), or a YOLOv8 hoop detector finds it in every frame (`--auto-rim`, for moving cameras and TV footage with cuts).
4. **Make/miss:** a shot counts once the ball is seen above the rim. It's a **make** if the ball's path crosses the rim line going down, between the rim edges. Otherwise it's a **miss**.


## Setup (Windows)

Needs **Python 3.12** (newer versions lack some packages) and an **NVIDIA GPU** for real-time speed.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install opencv-python omegaconf ultralytics gdown
```

Check that the GPU is picked up:
```
python -c "import torch; print(torch.cuda.is_available())"
```

> If installing `ultralytics` replaces torchvision with a CPU build (error: `Could not run 'torchvision::nms' ... 'CUDA' backend`), reinstall it:
> `pip uninstall -y torchvision` then `pip install torchvision --index-url https://download.pytorch.org/whl/cu126`

### Download the model weights (not included in the repo)

```
mkdir pretrained_weights
gdown 1nfECuSyJvPUmz3njZCdFERSQQbERt8FU -O pretrained_weights\wasb_basketball_best.pth.tar
curl -L -o hoop_best.pt https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/raw/master/best.pt
```

- `wasb_basketball_best.pth.tar`: WASB's pretrained basketball model (about 6MB)
- `hoop_best.pt`: YOLOv8 hoop detector, only needed for `--auto-rim` (about 6MB)

## Usage

**Recorded video, fixed camera (recommended).** Click the left edge of the rim, then the right edge, then press any key:
```
python live_shot_tracker.py --repo . --weights pretrained_weights\wasb_basketball_best.pth.tar --source myclip.mp4 --save myclip_out.mp4 --fixed-rim
```

**Moving camera or TV footage.** The hoop is found automatically:
```
python live_shot_tracker.py --repo . --weights pretrained_weights\wasb_basketball_best.pth.tar --source myclip.mp4 --save myclip_out.mp4 --auto-rim
```

**Live from a phone (experimental).** Install DroidCam on the phone, connect to the same Wi-Fi, and use the address the app shows:
```
python live_shot_tracker.py --repo . --weights pretrained_weights\wasb_basketball_best.pth.tar --source http://<phone-ip>:4747/video --fixed-rim
```
Press **space** in the preview once the hoop is in view, then click the rim.

### Options

| Option | Meaning |
| --- | --- |
| `--source` | Video file, webcam number (`0`, `1`) or stream URL |
| `--save out.mp4` | Save the output video |
| `--fixed-rim` | Camera doesn't move: keep the clicked rim where it is |
| `--auto-rim` | Find the hoop automatically every frame (needs `hoop_best.pt`) |
| `--zoom 8` | Only look at a box around the hoop. Helps when the hoop is small in the frame |
| `--thresh 0.3` | Lower values find the ball more often but give more false detections (default 0.5) |
| `--no-window` | Don't show a window (use with `--save`) |

**Keys while running:** `q` quit · `r` re-pick the rim · `c` reset the count

### Best camera setup

- Phone on a stand, completely still
- Side-diagonal angle (about 45° from the baseline), roughly 1.5–2.5m high, 5–7m from the hoop
- **1x zoom**: at 0.5x the hoop was found in only ~68% of frames, compared with ~95% at 1x
- Good lighting, hoop in the upper-middle of the frame with room above it for the arc

## Fine-tuning on your own footage

The pretrained model learned from NBA TV broadcasts, so it does worse on phone footage. To fix this:

1. Record clips from your usual camera spot into `my_clips\`.
2. Label the ball in each clip (click = ball here, space = no ball, `w`/`s` = skip 30 frames, `q` = save and quit):
   ```
   python label_tool.py my_clips\clip1.mp4
   ```
   Label runs of consecutive frames, such as whole shots. Labels save as `clip1.csv` next to the video.
3. Train:
   ```
   python finetune.py --repo . --weights pretrained_weights\wasb_basketball_best.pth.tar --data my_clips
   ```
   It prints the F1 score before and after, and saves the best model to `pretrained_weights\wasb_mine.pth.tar`.
4. Use it by passing `--weights pretrained_weights\wasb_mine.pth.tar`.

## Credits and licences

- **WASB-SBDT:** Tarashima et al., *Widely Applicable Strong Baseline for Sports Ball Detection and Tracking*, BMVC 2023. [github.com/nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT), MIT licence. The ball model and the original repo code come from here.
- **Hoop detector model:** from [avishah3/AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker). That repo doesn't state a licence, so it's used here for academic purposes only.
- **Ultralytics YOLOv8:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- **OpenCV, PyTorch:** used under their respective open-source licences.

