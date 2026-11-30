"""Join clips (free, local). Run from film1/.  python review/join.py OUT CLIP[:first:last] ...
Each segment's audio is cut or padded to its video length, so the frame count is the exact sum."""
import subprocess
import sys

FPS = 25


def frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return int(r.stdout.strip().strip(","))


out, specs = sys.argv[1], sys.argv[2:]
inputs, parts, total = [], [], 0
for i, spec in enumerate(specs):
    path, *rng = spec.split(":")
    first, last = (int(rng[0]), int(rng[1])) if rng else (0, frames(path) - 1)
    n = last - first + 1
    total += n
    inputs += ["-i", path]
    parts.append(f"[{i}:v]select='between(n\\,{first}\\,{last})',setpts=N/({FPS}*TB),setsar=1[v{i}]")
    parts.append(f"[{i}:a]atrim={first / FPS}:{(last + 1) / FPS},asetpts=PTS-STARTPTS,"
                 f"apad=whole_dur={n / FPS},atrim=0:{n / FPS},afade=t=in:d=0.02,"
                 f"afade=t=out:st={n / FPS - 0.02}:d=0.02[a{i}]")
graph = ";".join(parts) + ";" + "".join(f"[v{i}][a{i}]" for i in range(len(specs))) + f"concat=n={len(specs)}:v=1:a=1[v][a]"
subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                "-r", str(FPS), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out],
               check=True)
got = frames(out)
print(out, "frames", got, "expected", total)
assert got == total
