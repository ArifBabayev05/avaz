"""Real loopback WebSocket smoke, resume identity and held-out mining checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from build_question_benchmark import build
from mine_question_data import mine
import question_lab as lab


class MiningTest(unittest.TestCase):
    def test_eval_overlap_and_changed_words_never_become_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, heldout, punctuation = (root/name for name in ("source.jsonl", "eval.jsonl", "punct.jsonl"))
            examples = [{"audio": "a.wav", "text": "Bu hesab sizin adınızadır?", "duration": 4, "speaker": "a"},
                        {"audio": "b.wav", "text": "Bu xidmət hazırdır?", "duration": 4, "speaker": "a"},
                        {"audio": "c.wav", "text": "Ünvanı nə vaxt göndərək?", "duration": 4, "speaker": "b"},
                        {"audio": "d.wav", "text": "Ünvanı nə vaxt göndərək?", "duration": 4, "speaker": "b"}]
            source.write_text("".join(json.dumps(r)+"\n" for r in examples))
            heldout.write_text(json.dumps({"text": "bu hesab sizin adınızadır."})+"\n")
            punctuation.write_text(json.dumps({"audio": "b.wav", "text": "Başqa xidmət hazırdır?"})+"\n")
            selected, rejected = mine([source], heldout, punctuation)
            self.assertEqual(len(selected), 2)
            self.assertEqual(rejected["heldout_overlap"], 1)
            self.assertEqual(rejected["overlay_changed_words"], 1)
            self.assertEqual(rejected["duplicate_text"], 1)
            self.assertTrue(all(not r["eligible_for_training"] for r in selected))
            self.assertEqual(next(r["text"] for r in selected if r["audio"] == "b.wav"), "Bu xidmət hazırdır?")


class ReportTest(unittest.TestCase):
    def test_partial_or_duplicate_analysis_never_becomes_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(out=root)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                lab.report(args)
            row = {"id": "q", "seed": 0, "audio_sha256": "abc"}
            (root/"synthesis.jsonl").write_text(json.dumps(row)+"\n")
            lab.write_json(root/"analysis_complete.json", {"synthesis_sha256": lab.digest(root/"synthesis.jsonl")})
            (root/"analysis.jsonl").write_text((json.dumps(row)+"\n")*2)
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                lab.report(args)


class LoopbackTest(unittest.TestCase):
    def test_real_websocket_audio_resume_and_identity_guard(self):
        import uvicorn
        import server as tts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/"eval.jsonl"
            manifest.write_text("".join(json.dumps(r)+"\n" for r in build()))
            cfg = tts.Config(ckpt=str(root/"fake-ckpt"), ref=str(root/"fake-ref.wav"),
                             cache_dir="off", stt_model="", voices={}, token="", prewarm="")
            service = tts.TTSService(tts.FakeSynth(), cfg)
            app = tts.create_app(service)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{sock.getsockname()[1]}"
            original = lab.get_json
            args = SimpleNamespace(manifest=manifest, limit=2, out=root/"run", server=base,
                                   studio="http://test-studio.invalid", seeds=[0, 1], voice="", temperature=.8,
                                   cfm_steps=0, exaggeration=.5, cfg_weight=.5,
                                   reference_file=[], idle_grace=0, pause=0)
            try:
                deadline = time.monotonic()+10
                while not server.started:
                    if time.monotonic() > deadline:
                        self.fail("loopback server did not start")
                    time.sleep(.02)
                def status(url):
                    if url.startswith(args.studio):
                        return {"queue": {"queued": 0, "running": None, "live_active": 0}}
                    return original(url)
                with patch.object(lab, "get_json", side_effect=status), redirect_stdout(io.StringIO()):
                    lab.synth(args)
                    first = (args.out/"synthesis.jsonl").read_bytes()
                    lab.synth(args)
                    self.assertEqual((args.out/"synthesis.jsonl").read_bytes(), first)
                    args.temperature = .7
                    with self.assertRaisesRegex(SystemExit, "identity changed"):
                        lab.synth(args)
                    args.cfm_steps = 32
                    with self.assertRaisesRegex(ValueError, "outside resident server limits"):
                        lab.synth(args)
                rows = lab.read_jsonl(args.out/"synthesis.jsonl")
                self.assertEqual(len(rows), 4)
                for row in rows:
                    self.assertTrue(row["events"][-1]["type"] == "done")
                    self.assertEqual(lab.digest(args.out/row["audio"]), row["audio_sha256"])
            finally:
                server.should_exit = True
                thread.join(timeout=5)
                sock.close()


if __name__ == "__main__":
    unittest.main()
