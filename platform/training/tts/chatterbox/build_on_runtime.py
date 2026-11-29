"""Build chatterbox-v2/v3/v4 inside the training runtime (no separate CPU session, no Drive round trip before training).

Steps: YouTube v1 clean set from tts/data/chatterbox-v1.tar, YouTube v2 Kaggle labels (prepared/youtube-az-v2, agreement
>= V2_MIN_AGREE; extracted from the single prepared/youtube-az-v2-audio.tar when it exists; INCLUDE_YOUTUBE_V2 = False skips them), LocalDoc 80 h (localdoc_fetch.py, resumable), owner voice,
prepare_data.py --pack; the tar is then copied to Drive tts/data/ and the Drive mount is flushed and verified. (A runtime
deleted before the Drive FUSE finished uploading loses the file - that is how the first v2 tar was lost.)
Run in train_colab.ipynb right after the config cell:
    exec(open("/content/drive/MyDrive/AzCall-backup/tts/code/build_on_runtime.py").read())
or from the Colab Terminal while another dataset trains in the kernel (no unmount, local tar removed after the copy):
    cd /content && nohup python -c "DATASET='chatterbox-v4'; SKIP_FLUSH=True; exec(open('/content/drive/MyDrive/AzCall-backup/tts/code/build_on_runtime.py').read())" > /content/build_v4.log 2>&1 &
"""
import json
import os
import pathlib
import subprocess
import time

BASE = pathlib.Path("/content/drive/MyDrive/AzCall-backup/tts")
DATA = pathlib.Path("/content/data")
DATA.mkdir(parents=True, exist_ok=True)
NAME = globals().get("DATASET", "chatterbox-v2")
LOCALDOC_HOURS = globals().get("LOCALDOC_HOURS", 80)
MAX_CPS = globals().get("MAX_CPS", 17.0)  # speaking-rate cap (chars/s of raw text; YouTube v2 p90 = 17.0, > 30 s pause-less clips sit at 15.5 median)
_t_all = time.time()
if (DATA / NAME / "manifest.jsonl").exists() and (BASE / "data" / f"{NAME}.tar").exists():
    print(f"{NAME} already built and on Drive - nothing to do")
    raise SystemExit  # noqa: F821 - harmless inside exec(): stops this cell only
subprocess.run(f"mkdir -p {DATA}/code && cp -r {BASE}/code/. {DATA}/code/ && pip -q install soundfile librosa num2words 2>&1 | tail -1",
               shell=True, check=True)
if not (DATA / "chatterbox-v1").is_dir():
    subprocess.run(f"cd {DATA} && tar -xf {BASE}/data/chatterbox-v1.tar", shell=True, check=True)
rows = [json.loads(l) for l in open(DATA / "chatterbox-v1" / "manifest.jsonl", encoding="utf-8")]
v1 = [{"audio": f"chatterbox-v1/wavs/{r['id']}.wav", "text": r.get("text_raw") or r["text"], "speaker": r["speaker"],
       "duration": r["duration"]} for r in rows]
print("youtube v1", len(v1), round(sum(r["duration"] for r in v1) / 3600, 1), "h", flush=True)
exec(open(BASE / "code" / "localdoc_fetch.py").read())  # noqa: S102 - defines `ld`, resumable, stops at LOCALDOC_HOURS
# YouTube round 2 (Kaggle label_gpu.py, agreement-filtered) when its labels exist on Drive: prepared/youtube-az-v2/
V2_MIN_AGREE = globals().get("V2_MIN_AGREE", 0.85)
PREP = BASE.parent / "prepared" / "youtube-az-v2"
yt2 = []
PACKED = BASE.parent / "prepared" / "youtube-az-v2-audio.tar"  # all 24k clips + manifests as ONE tar (Kaggle pack kernel)
if globals().get("INCLUDE_YOUTUBE_V2", True) and (PACKED.exists() or PREP.is_dir()):
    if PACKED.exists() and not (DATA / "youtube-az-v2" / "audio").is_dir():
        # members are yt2/audio/*.flac + yt2/manifest.*.jsonl; manifests reference youtube-az-v2/audio/<id>.flac
        _t0 = time.time()
        subprocess.run(f"cd {DATA} && tar -xf {PACKED} && rm -rf youtube-az-v2 && mv yt2 youtube-az-v2", shell=True, check=True)
        print(f"youtube v2 tar extracted in {time.time() - _t0:.0f} s", flush=True)
    elif not PACKED.exists():
        (DATA / "youtube-az-v2").mkdir(exist_ok=True)  # slow path: ~1 file/s over the Drive FUSE
        subprocess.run(f"rsync -a --exclude '*.tmp' {PREP}/ {DATA}/youtube-az-v2/", shell=True, check=False)
    def _load_yt2(dirname):
        rows = []
        for mf in (DATA / dirname).glob("manifest.*.jsonl"):
            for line in open(mf, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("skipped") or r.get("agreement", 0) < V2_MIN_AGREE or not (DATA / r["audio"]).exists():
                    continue
                rows.append({"audio": r["audio"], "text": r["text"], "speaker": "yt2-" + r["media"], "duration": r["duration"]})
        return rows
    yt2 = _load_yt2("youtube-az-v2")
    print("youtube v2", len(yt2), round(sum(r["duration"] for r in yt2) / 3600, 1), "h (speaker = video id)", flush=True)
    # round-2 LONG clips (> 30 s) re-split on Kaggle into <= 25 s pieces (training/tts/kaggle/resegment): one tar, members
    # yt2long/audio/*.flac + yt2long/manifest.*.jsonl; the manifests reference youtube-az-v2-long/audio/<id>.flac
    PACKED_LONG = BASE.parent / "prepared" / "youtube-az-v2-long-audio.tar"
    if globals().get("INCLUDE_YOUTUBE_V2_LONG", True) and PACKED_LONG.exists():
        if not (DATA / "youtube-az-v2-long" / "audio").is_dir():
            subprocess.run(f"cd {DATA} && tar -xf {PACKED_LONG} && rm -rf youtube-az-v2-long && mv yt2long youtube-az-v2-long", shell=True, check=True)
        yt2_long = _load_yt2("youtube-az-v2-long")
        print("youtube v2 long (re-split)", len(yt2_long), round(sum(r["duration"] for r in yt2_long) / 3600, 1), "h", flush=True)
        yt2 += yt2_long
manifest = DATA / f"{NAME}-sources.jsonl"
with manifest.open("w", encoding="utf-8") as f:
    for r in v1 + yt2 + ld:  # noqa: F821 - ld comes from localdoc_fetch
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
if not (DATA / "owner-voice-v1").is_dir():
    subprocess.run(f"cd {DATA} && tar -xf {BASE.parent}/raw/owner-voice-v1.tar", shell=True, check=True)
workers = max(2, min(6, (os.cpu_count() or 4) - 4))  # leave cores for the Jupyter kernel: a starved kernel shows as 'Connecting…' for minutes
subprocess.run(f"python {DATA}/code/prepare_data.py --manifest {manifest} --manifest {DATA}/owner-voice-v1/manifest.jsonl "
               f"--root {DATA} --out {DATA}/{NAME} --max-dur 30 --max-cps {MAX_CPS} --keep-all arif --max-speaker-share 0.10 --workers {workers} --pack",
               shell=True, check=True)
tar = DATA / f"{NAME}.tar"
_t0 = time.time()
subprocess.run(f"cp {tar} {BASE}/data/{NAME}.tar", shell=True, check=True)
if globals().get("SKIP_FLUSH"):
    # terminal/nohup mode (building the NEXT dataset while the kernel trains): never unmount the kernel's Drive; the FUSE
    # write-back finishes while the session stays alive - verify from the Mac with rclone before deleting the runtime.
    _size = tar.stat().st_size
    tar.unlink()  # keep the local disk free; the extracted <NAME>/ dir stays for training in this same runtime
    print(f"{NAME}.tar handed to the Drive FUSE: {_size / 1e9:.2f} GB (upload continues in the background); whole build "
          f"{(time.time() - _t_all) / 60:.0f} min", flush=True)
else:
    from google.colab import drive  # noqa: E402

    drive.flush_and_unmount()
    drive.mount("/content/drive")
    _size = (BASE / "data" / f"{NAME}.tar").stat().st_size
    assert _size == tar.stat().st_size, f"Drive copy incomplete: {_size} vs {tar.stat().st_size}"
    print(f"{NAME}.tar on Drive: {_size / 1e9:.2f} GB, copied+flushed in {time.time() - _t0:.0f} s; whole build {(time.time() - _t_all) / 60:.0f} min", flush=True)
