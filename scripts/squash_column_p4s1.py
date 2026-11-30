"""Lower the water column in Part 4 shot 1 (free, local). Run from film1/.
Same idea as squash_column.py, but this column is NOT brighter than the sky (backlit, only warmer),
so the SIGNED difference from a clean sky is moved. Was: split off the brightening above the horizon, put it back at SCALE
of its height. Differences: the horizon moves per frame, and dark/warm foreground (arm, hull) is protected."""
import subprocess
import numpy as np
import cv2

SRC = "clips/part4_shot1_seed417.mp4"
OUT = "clips/part4_shot1_lowcolumn.mp4"
W, H, ROI_W, ROI_H, SCALE = 2206, 946, 660, 700, 0.30
FIRST, LAST, RAMP = 15, 112, 10  # frames with the column; effect ramps out over the last RAMP

raw = subprocess.run(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True, check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
assert len(frames) == 154


def horizon(f):
    col = f[480:680, :50].astype(np.float32).mean(axis=(1, 2))
    return 480 + int(np.argmin(np.diff(cv2.GaussianBlur(col[:, None], (1, 5), 0).ravel())))


hz = np.array([horizon(f) for f in frames], np.float32)
hz = np.array([np.median(hz[max(i - 4, 0):i + 5]) for i in range(len(hz))])  # reject jumps from spray
hz[100:] = np.minimum(hz[100:], hz[100])  # detector locks on foam late in the shot

plate0 = frames[0, :ROI_H, :ROI_W].astype(np.float32)
plate0[:8] = plate0[8:9]  # dark line at the top of the frame
plate0[:, 580:] = plate0[:, 579:580]  # Eduardo starts right of here in frame 0
x = np.arange(ROI_W, dtype=np.float32)
y = np.arange(ROI_H, dtype=np.float32)

enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-i", SRC, "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", OUT],
                       stdin=subprocess.PIPE)
# the swinging arm crosses the column: (x, y, thickness) along the arm, per frame
ARM = {40: [(750, 440, 140), (610, 510, 120), (500, 575, 70), (360, 635, 90)],
       41: [(750, 450, 140), (590, 515, 110), (440, 550, 65), (320, 560, 90)],
       42: [(750, 450, 140), (600, 455, 130), (520, 420, 130), (450, 400, 110)]}


def arm_mask(i):
    m = np.zeros((H, W), np.uint8)
    for (x0, y0, w0), (x1, y1, w1) in zip(ARM[i], ARM[i][1:]):
        cv2.line(m, (x0, y0), (x1, y1), 255, (w0 + w1) // 2)
    return cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32) / 255


for i, f in enumerate(frames):
    out = f.copy()
    if FIRST <= i <= LAST:
        base = int(hz[i]) - 3  # stay just above the horizon: the sea stays untouched
        shift = np.float32([[1, 0, 0], [0, 1, hz[i] - hz[0]]])
        plate = cv2.warpAffine(plate0, shift, (ROI_W, ROI_H), borderMode=cv2.BORDER_REPLICATE)[:base]
        roi = f[:base, :ROI_W].astype(np.float32)
        d = roi - plate
        # foreground = much darker than the sky (-75; the column itself reaches -55), or clearly warm (skin, shirt, wood)
        fg = ((d.mean(axis=2) < -75) | (roi[..., 0] - roi[..., 2] > 24)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.GaussianBlur(cv2.dilate(fg, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)
        # camera exposure/pan change: sampled in the top rows left and right of the column, applied per x
        left = np.median(d[:, :30], axis=1)
        right = np.median(d[:, 560:600], axis=1)
        top_l, top_r = np.median(left[10:80], axis=0), np.median(right[10:80], axis=0)
        mix = np.clip((x - 15) / 565.0, 0, 1)[None, :, None]
        drift = top_l * (1 - mix) + top_r * mix
        side = np.clip((ROI_W - x) / 60.0, 0, 1)
        keep = (side[None, :] * (1 - fg))[..., None]
        diff = (d - drift) * keep
        y_src = base - (base - y[:base]) / SCALE
        fade = np.clip(y_src / 380.0, 0, 1)
        fade = (fade * fade * (3 - 2 * fade))[:, None, None]
        map_y = np.repeat(np.clip(y_src, 0, base - 1)[:, None], ROI_W, 1).astype(np.float32)
        # a lower column is also narrower at the top, else the cap is flat and the side spray turns into streaks
        cx = np.interp(i, [15, 24, 40, 60, 90], [230, 280, 345, 350, 370])
        h = np.clip((base - y[:base]) / (SCALE * base), 0, 1)[:, None]
        map_xn = (cx + (x[None, :] - cx) / (1 - 0.35 * h)).astype(np.float32)
        lateral = np.exp(-(np.abs(x[None, :] - cx) / (420 - 290 * h)) ** 4)[..., None]
        small = cv2.GaussianBlur(np.maximum(diff, -45), (1, 0), sigmaX=0.1, sigmaY=1.0)  # less aliasing when squashed
        moved = cv2.remap(small, map_xn, map_y, cv2.INTER_LINEAR) * fade * lateral * (y_src[:, None, None] >= 0) * keep
        if i == 39:
            clean = moved  # last frame with the arm clear of the column
        if i in ARM:
            moved = clean[:base] if len(clean) >= base else np.pad(clean, ((0, base - len(clean)), (0, 0), (0, 0)), 'edge')
        amount = min(1.0, (LAST - i) / RAMP)
        out[:base, :ROI_W] = np.clip(roi + amount * (moved - diff), 0, 255).astype(np.uint8)
        if i in ARM:  # put the real arm back: inside its path, pixels that are warmer or darker than water
            warm = np.clip((f[..., 0].astype(np.float32) - f[..., 2] - 9) / 8, 0, 1)
            dark = np.clip((165 - f.astype(np.float32).mean(axis=2)) / 20, 0, 1)
            a = (arm_mask(i) * np.maximum(warm, dark))[..., None]
            out = np.clip(a * f + (1 - a) * out, 0, 255).astype(np.uint8)
    enc.stdin.write(out.tobytes())
enc.stdin.close()
assert enc.wait() == 0
print("ok", len(frames), "->", OUT, "horizon", int(hz[FIRST:LAST].min()), int(hz[FIRST:LAST].max()))
