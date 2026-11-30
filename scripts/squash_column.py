"""Lower the water column in the cut 3 retake to about half height (free, local).
Run from film1/. Splits each frame into background + brightening above the water line,
then puts the brightening back at SCALE of its height. Tuned to this one clip."""
import subprocess
import numpy as np
import cv2

SRC = "clips/part3_cut3_take2_seed417.mp4"
OUT = "clips/part3_cut3_take2_lowcolumn.mp4"
W, H, Y_BASE, SCALE, FLOOR, ROI_W = 2206, 946, 628, 0.45, 2.0, 700  # Y_BASE = horizon: the sea stays untouched
# x of the ship's stern at known frames: nothing right of it is touched
STERN = ([0, 35, 66, 110, 129], [468, 525, 568, 636, 668])

raw = subprocess.run(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True, check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)

plate = frames[0, :Y_BASE, :ROI_W].astype(np.float32)
late = frames[129, :Y_BASE, :ROI_W].astype(np.float32)  # ship has moved right: empty sky behind it
match = (plate[:, 380:440] - late[:, 380:440]).mean(axis=1, keepdims=True)
plate[:, 440:660] = late[:, 440:660] + match

y = np.arange(Y_BASE, dtype=np.float32)
y_src = Y_BASE - (Y_BASE - y) / SCALE
top_fade = np.clip(y_src / 260.0, 0, 1)  # the source column leaves the frame: soften the new top
top_fade = top_fade * top_fade * (3 - 2 * top_fade)
map_y = np.repeat(np.clip(y_src, 0, Y_BASE - 1)[:, None], ROI_W, 1).astype(np.float32)
map_x = np.repeat(np.arange(ROI_W, dtype=np.float32)[None, :], Y_BASE, 0)
x = np.arange(ROI_W, dtype=np.float32)

enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-i", SRC, "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", OUT],
                       stdin=subprocess.PIPE)
for i, f in enumerate(frames):
    out = f.copy()
    roi = f[:Y_BASE, :ROI_W].astype(np.float32)
    stern = np.interp(i, *STERN)
    side = np.clip((stern - 6 - x) / 24.0, 0, 1)  # feather out before the ship
    drift = np.median(roi[:, :80] - plate[:, :80], axis=1, keepdims=True)  # exposure change since frame 0
    diff = np.clip(roi - plate - drift - FLOOR, 0, None) * (side * np.clip((x - 120) / 80.0, 0, 1))[None, :, None]
    diff = cv2.GaussianBlur(diff, (0, 0), 1.0)
    moved = cv2.remap(diff, map_x, map_y, cv2.INTER_AREA) * (top_fade * (y_src >= 0))[:, None, None]
    out[:Y_BASE, :ROI_W] = np.clip(roi - diff + moved, 0, 255).astype(np.uint8)
    enc.stdin.write(out.tobytes())
enc.stdin.close()
assert enc.wait() == 0 and len(frames) == 130
print("ok", len(frames), "frames ->", OUT)
