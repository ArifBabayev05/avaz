"""LocalDoc azerbaijani_asr -> clean 2-15 s clips for chatterbox-v2 (Colab helper).

Replaces the streaming cell of build_v2_colab.ipynb: whole parquet shards are downloaded (resumable, retried) and
taken from all over the corpus (every 4th shard first) for speaker diversity. Reuses the clips an earlier attempt
already wrote (in-memory `ld` or localdoc/ld.jsonl). Run inside the notebook:
    exec(open("/content/drive/MyDrive/AzCall-backup/tts/code/localdoc_fetch.py").read())
"""
import io
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

LOCALDOC_HOURS = globals().get("LOCALDOC_HOURS", 80)
REPO, N_SHARDS = "LocalDoc/azerbaijani_asr", 76
DATA = pathlib.Path("/content/data")
out = DATA / "localdoc" / "wavs"
out.mkdir(parents=True, exist_ok=True)
state = DATA / "localdoc" / "ld.jsonl"


def snr_db(x, n=400):
    f = x[: len(x) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-10)
    return float(np.percentile(e, 90) - np.percentile(e, 10))


prev = globals().get("ld") or ([json.loads(l) for l in open(state, encoding="utf-8")] if state.exists() else [])
ld = [r for r in prev if (DATA / r["audio"]).exists()]
have = {pathlib.Path(r["audio"]).stem for r in ld}
hours = sum(r["duration"] for r in ld) / 3600
print(f"resuming with {len(ld)} clips {hours:.1f} h", flush=True)
order = [i for k in range(4) for i in range(k, N_SHARDS, 4)]  # 0,4,8,... then 1,5,9,...: spread over the corpus
for shard in order:
    if hours >= LOCALDOC_HOURS:
        break
    fn = f"data/train-{shard:05d}-of-{N_SHARDS:05d}.parquet"
    path = None
    for attempt in range(4):
        try:
            path = hf_hub_download(REPO, fn, repo_type="dataset")
            break
        except Exception as error:  # noqa: BLE001
            print("download retry", shard, type(error).__name__, str(error)[:120], flush=True)
            time.sleep(10 * (attempt + 1))
    if path is None:
        continue
    pf = pq.ParquetFile(path)
    seen = kept = 0
    for batch in pf.iter_batches(batch_size=32, columns=["audio", "text", "duration", "audio_file"]):
        for ex in batch.to_pylist():
            seen += 1
            d = float(ex["duration"] or 0)
            if not (2.0 <= d <= 15.0) or len((ex["text"] or "").split()) < 2:
                continue
            cid = pathlib.Path(ex["audio_file"] or ex["audio"].get("path") or f"{shard}_{seen}").stem
            if cid in have:
                continue
            try:
                x, _ = librosa.load(io.BytesIO(ex["audio"]["bytes"]), sr=16000, mono=True)
            except Exception:  # noqa: BLE001
                continue
            x = np.asarray(x, dtype=np.float32)
            if len(x) < 2 * 16000 or snr_db(x) < 18 or np.mean(np.abs(x) > 0.99) > 0.001:
                continue
            sf.write(out / f"{cid}.wav", x, 16000, subtype="PCM_16")
            ld.append({"audio": f"localdoc/wavs/{cid}.wav", "text": ex["text"], "speaker": "ld-" + cid.split("_")[0], "duration": d})
            have.add(cid)
            hours += d / 3600
            kept += 1
            if hours >= LOCALDOC_HOURS:
                break
        if hours >= LOCALDOC_HOURS:
            break
    with state.open("w", encoding="utf-8") as f:
        for r in ld:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"shard {shard}: seen {seen} kept {kept} | total {len(ld)} clips {hours:.1f} h", flush=True)
    try:
        os.remove(os.path.realpath(path))
        os.remove(path)
    except OSError:
        pass
print("localdoc", len(ld), round(hours, 1), "h")
