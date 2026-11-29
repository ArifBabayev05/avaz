"""Mac half of Söhbətgah round 2: walk round2.txt from the END (Kaggle's CPU kernel walks it from the start), 3 workers:
yt-dlp bestaudio -> ogg/opus 40 kb/s mono 16 kHz (PyAV) -> rclone move to Drive raw/sohbetgah/audio. Skips ids already on Drive
(listing refreshed every 2 min) and stops when it reaches episodes Kaggle has done."""
import os, subprocess, threading, time, pathlib, av
from concurrent.futures import ThreadPoolExecutor
S = pathlib.Path(os.path.expanduser("~/AzCallLocal/sohbetgah")); W = S / "r2"; W.mkdir(exist_ok=True)
YT = "/Users/arif/Desktop/Projects/AzCall/work/yt/venv/bin/yt-dlp"; DRIVE = "gdrive:AzCall-backup/raw/sohbetgah/audio"
urls = list(reversed(open(S / "round2.txt").read().split()))
lock = threading.Lock(); cache = {"t": 0, "ids": set()}; stop = threading.Event()
def on_drive():
    with lock:
        if time.time() - cache["t"] > 120:
            out = subprocess.run(["rclone", "lsf", DRIVE + "/"], capture_output=True, text=True).stdout.split()
            cache.update(t=time.time(), ids={pathlib.Path(x).stem for x in out})
        return cache["ids"]
def transcode(src, dst):
    tmp = str(dst) + ".tmp.ogg"
    with av.open(str(src)) as inp, av.open(tmp, "w", format="ogg") as out:
        st = out.add_stream("libopus", rate=16000); st.bit_rate = 40000; st.layout = "mono"
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in inp.decode(audio=0):
            for f in rs.resample(frame):
                for p in st.encode(f): out.mux(p)
        for p in st.encode(None): out.mux(p)
    os.replace(tmp, dst)
done_streak = 0
def work(url):
    global done_streak
    vid = url.split("=")[-1]
    if stop.is_set(): return
    if vid in on_drive():
        return
    time.sleep(5 + hash(vid) % 10)  # polite pacing (YouTube flags bursts as bots)
    t0 = time.time()
    r = subprocess.run([YT, "-f", "bestaudio[ext=webm]/bestaudio", "-o", str(W / f"{vid}.%(ext)s"), "--no-playlist", "--retries", "5", "--no-progress", url], capture_output=True, text=True)
    src = [p for p in W.glob(f"{vid}.*") if not p.name.endswith((".part", ".ytdl", ".ogg"))]
    if r.returncode or not src: print(vid, "download failed", flush=True); return
    dst = W / f"{vid}.ogg"
    try: transcode(src[0], dst)
    except Exception as e: print(vid, "transcode failed", e, flush=True); return
    finally: src[0].unlink(missing_ok=True)
    if vid in on_drive(): dst.unlink(); return   # Kaggle got it meanwhile
    subprocess.run(["rclone", "moveto", str(dst), f"{DRIVE}/{vid}.ogg", "--drive-chunk-size", "32M", "--stats", "0"], capture_output=True)
    print(time.strftime("%H:%M"), vid, f"{time.time() - t0:.0f} s", flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(work, urls))
print("mac round 2 done", time.strftime("%F %T"))
