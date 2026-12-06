"""Block until both NVIDIA GPUs have been close to idle for a full window.

Samples nvidia-smi every --interval seconds. Exits 0 once the last --minutes of
samples are all present and, for every GPU, mean util <= --mean and the 90th
percentile <= --p90. Prints one progress line every 5 minutes (to the log).
"""
import argparse, subprocess, time, statistics, sys, datetime

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=15)
ap.add_argument("--interval", type=float, default=10)
ap.add_argument("--mean", type=float, default=5.0)
ap.add_argument("--p90", type=float, default=15.0)
ap.add_argument("--log", default=None)
a = ap.parse_args()

need = int(a.minutes * 60 / a.interval)
hist = []  # list of [util per gpu]
last_print = 0.0
logf = open(a.log, "a", buffering=1) if a.log else None


def say(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    if logf:
        logf.write(line + "\n")
    print(line, flush=True)


def sample():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = [r.split(",") for r in out.strip().splitlines()]
    return [float(r[1]) for r in rows], [float(r[2]) for r in rows]


while True:
    try:
        util, mem = sample()
    except Exception as e:  # transient nvidia-smi failure
        say(f"sample failed: {e}")
        time.sleep(a.interval)
        continue
    hist.append(util)
    hist = hist[-need:]
    ok = len(hist) >= need
    stats = []
    for g in range(len(util)):
        col = sorted(h[g] for h in hist)
        mean = statistics.fmean(col)
        p90 = col[int(0.9 * (len(col) - 1))]
        stats.append((mean, p90))
        if mean > a.mean or p90 > a.p90:
            ok = False
    now = time.time()
    if now - last_print > 300:
        last_print = now
        s = " | ".join(f"gpu{g} now {util[g]:.0f}% mean {m:.1f} p90 {p:.0f} vram {mem[g]:.0f}MiB"
                       for g, (m, p) in enumerate(stats))
        say(f"window {len(hist)}/{need}: {s}")
    if ok:
        s = " | ".join(f"gpu{g} mean {m:.1f}% p90 {p:.0f}% vram {mem[g]:.0f}MiB"
                       for g, (m, p) in enumerate(stats))
        say(f"IDLE for {a.minutes} min: {s}")
        sys.exit(0)
    time.sleep(a.interval)
