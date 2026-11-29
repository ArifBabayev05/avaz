"""webm (opus ~130 kb/s stereo 48 kHz) -> ogg/opus 40 kb/s mono 16 kHz: the ASR labeller and the TTS data are 16 kHz mono
anyway; 3x smaller files for the slow uplink. Source deleted after a successful encode."""
import sys, os, glob, time, av
src_dir, dst_dir = sys.argv[1], sys.argv[2]
shard, shards = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
import zlib
os.makedirs(dst_dir, exist_ok=True)
for src in sorted(glob.glob(os.path.join(src_dir, "*.webm"))):
    if not os.path.exists(src) or time.time() - os.path.getmtime(src) < 120: continue
    if zlib.crc32(os.path.basename(src).encode()) % shards != shard: continue
    vid = os.path.basename(src)[:-5]; dst = os.path.join(dst_dir, vid + ".ogg"); tmp = dst + ".tmp.ogg"
    t0 = time.time()
    try:
        _ok = os.path.getsize(src) > 0
    except OSError:
        continue
    with av.open(src) as inp, av.open(tmp, "w", format="ogg") as out:
        st = out.add_stream("libopus", rate=16000); st.bit_rate = 40000; st.layout = "mono"
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in inp.decode(audio=0):
            for f in rs.resample(frame):
                for p in st.encode(f): out.mux(p)
        for f in rs.resample(None):
            for p in st.encode(f): out.mux(p)
        for p in st.encode(None): out.mux(p)
    os.replace(tmp, dst); os.remove(src)
    print(f"{vid}: {os.path.getsize(dst) / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
