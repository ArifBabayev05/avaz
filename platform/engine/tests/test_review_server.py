from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from azcall.review_server import REVIEW_HTML, build_gold, create_review_server


def draft(source: str, annotator: str, text: str) -> dict:
    return {
        "schema_version": 2,
        "annotation_guideline_version": 2,
        "source_id": source,
        "annotator": annotator,
        "review_status": "draft",
        "annotation_provenance": {
            "workflow": "blind_text_and_role_v2",
            "presegmented_timestamps": True,
            "model_candidates_revealed": False,
        },
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "role": "operator",
                "text": text,
                "overlap": False,
                "unintelligible": False,
            }
        ],
    }


class ReviewServerTests(unittest.TestCase):
    def test_fresh_gold_ui_does_not_prefill_model_roles_or_text(self) -> None:
        self.assertIn("Rol seçin", REVIEW_HTML)
        self.assertNotIn("row.suggested_role", REVIEW_HTML)
        self.assertIn("row._existingDraft?(row.text||''):''", REVIEW_HTML)
        self.assertIn("gold-dan çıxarır", REVIEW_HTML)
        self.assertIn("assisted-review", REVIEW_HTML)
        self.assertIn("syncOverlapFlags", REVIEW_HTML)
        self.assertIn("localStorage.setItem", REVIEW_HTML)
        self.assertIn("ov.disabled=true", REVIEW_HTML)
        self.assertIn('id="progress"', REVIEW_HTML)
        self.assertIn("async function refreshProgress()", REVIEW_HTML)
        self.assertIn("await refreshProgress();await render(0)", REVIEW_HTML)
        self.assertIn("clearLocalDraft();await refreshProgress()", REVIEW_HTML)
        self.assertIn("requestedAnnotator=params.get('annotator')", REVIEW_HTML)
        self.assertIn("$('annotator').value=requestedAnnotator", REVIEW_HTML)

    def test_build_gold_derives_overlap_from_timing_and_roles(self) -> None:
        call = {"source_id": "a" * 16}
        payload = {
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": True,
                    "unintelligible": False,
                },
                {
                    "start": 0.5,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Buyurun",
                    "overlap": True,
                    "unintelligible": False,
                },
                {
                    "start": 1.5,
                    "end": 2.5,
                    "role": "customer",
                    "text": "Alo",
                    "overlap": False,
                    "unintelligible": False,
                },
            ],
        }

        gold = build_gold(call, payload)

        self.assertEqual(
            [segment["overlap"] for segment in gold["segments"]],
            [True, False, True],
        )

    def test_build_gold_ignores_completely_empty_placeholder_rows(self) -> None:
        call = {"source_id": "a" * 16}
        payload = {
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 1.0,
                    "end": 2.0,
                    "role": "",
                    "text": "",
                    "overlap": False,
                    "unintelligible": False,
                },
            ],
        }

        gold = build_gold(call, payload)

        self.assertEqual(len(gold["segments"]), 1)

    def test_private_adjudication_get_and_save_flow(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packet = Path(raw)
            source = "a" * 16
            (packet / "audio").mkdir()
            (packet / "audio" / "call_01.wav").write_bytes(b"0123456789")
            for annotator, text in (("reviewer-a", "Salam"), ("reviewer-b", "Salam")):
                directory = packet / "gold" / "drafts" / annotator
                directory.mkdir(parents=True)
                (directory / "call_01.json").write_text(
                    json.dumps(draft(source, annotator, text)), encoding="utf-8"
                )
            warning_draft = draft(source, "reviewer-warning", "Salam")
            warning_draft["segments"][0]["end"] = 8.0
            warning_dir = packet / "gold" / "drafts" / "reviewer-warning"
            warning_dir.mkdir(parents=True)
            (warning_dir / "call_01.json").write_text(
                json.dumps(warning_draft), encoding="utf-8"
            )
            (packet / "gold" / "drafts" / "reviewer-a" / "call_99.json").write_text(
                json.dumps(draft(source, "reviewer-a", "stale")), encoding="utf-8"
            )
            (packet / "gold" / "adjudicated").mkdir(parents=True)
            (packet / "gold" / "adjudicated" / "call_99.json").write_text(
                json.dumps(draft(source, "reviewer-c", "stale")), encoding="utf-8"
            )
            assisted = draft(source, "reviewer-assisted", "Salam")
            assisted["annotation_provenance"]["model_candidates_revealed"] = True
            assisted_dir = packet / "gold" / "drafts" / "reviewer-assisted"
            assisted_dir.mkdir(parents=True)
            (assisted_dir / "call_01.json").write_text(
                json.dumps(assisted), encoding="utf-8"
            )
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source,
                                "audio_file": "audio/call_01.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            server, token = create_review_server(packet, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port, timeout=5
                )
                connection.request("GET", "/api/tasks?token=wrong")
                unauthorized = connection.getresponse()
                unauthorized.read()
                self.assertEqual(unauthorized.status, 403)

                connection.request(
                    "GET",
                    "/api/session",
                    headers={"Origin": "http://localhost:3000"},
                )
                session_response = connection.getresponse()
                session = json.loads(session_response.read())
                self.assertEqual(session_response.status, 200)
                self.assertEqual(session["token"], token)
                self.assertEqual(
                    session_response.getheader("Access-Control-Allow-Origin"),
                    "http://localhost:3000",
                )

                connection.request("GET", "/api/session")
                rejected_session = connection.getresponse()
                rejected_session.read()
                self.assertEqual(rejected_session.status, 403)

                connection.request(
                    "GET",
                    f"/api/tasks?token={token}",
                    headers={"Origin": "http://localhost:3000"},
                )
                cors_response = connection.getresponse()
                cors_response.read()
                self.assertEqual(cors_response.status, 200)
                self.assertEqual(
                    cors_response.getheader("Access-Control-Allow-Origin"),
                    "http://localhost:3000",
                )

                connection.request(
                    "GET",
                    f"/api/audio/call_01?token={token}",
                    headers={
                        "Origin": "http://localhost:3000",
                        "Range": "bytes=3-6",
                    },
                )
                range_response = connection.getresponse()
                range_body = range_response.read()
                self.assertEqual(range_response.status, 206)
                self.assertEqual(range_body, b"3456")
                self.assertEqual(
                    range_response.getheader("Content-Range"), "bytes 3-6/10"
                )
                self.assertEqual(range_response.getheader("Accept-Ranges"), "bytes")

                connection.request(
                    "OPTIONS",
                    f"/api/tasks?token={token}",
                    headers={"Origin": "http://localhost:3000"},
                )
                options_response = connection.getresponse()
                options_response.read()
                self.assertEqual(options_response.status, 204)

                connection.request(
                    "GET", f"/api/gold/call_01?annotator=reviewer-a&token={token}"
                )
                saved_draft_response = connection.getresponse()
                saved_draft = json.loads(saved_draft_response.read())
                self.assertEqual(saved_draft_response.status, 200)
                self.assertEqual(saved_draft["annotator"], "reviewer-a")

                connection.request("GET", f"/api/progress?token={token}")
                progress_response = connection.getresponse()
                progress = json.loads(progress_response.read())
                self.assertEqual(progress_response.status, 200)
                self.assertEqual(progress["draft_counts"]["reviewer-a"], 1)
                self.assertEqual(progress["draft_counts"]["reviewer-b"], 1)
                self.assertEqual(progress["blind_draft_counts"]["reviewer-a"], 1)
                self.assertEqual(
                    progress["blind_draft_counts"]["reviewer-assisted"], 0
                )
                self.assertEqual(
                    progress["assisted_draft_counts"]["reviewer-assisted"], 1
                )
                self.assertEqual(progress["quality_review_call_ids"]["reviewer-a"], [])
                self.assertEqual(
                    progress["quality_review_call_ids"]["reviewer-warning"],
                    ["call_01"],
                )
                self.assertEqual(
                    progress["quality_warnings"]["reviewer-warning"]["call_01"][0][
                        "code"
                    ],
                    "SPARSE_LONG_SPEECH_SEGMENT",
                )
                self.assertEqual(progress["adjudicated_count"], 0)
                self.assertEqual(progress["production_adjudicated_count"], 0)

                path = (
                    "/api/adjudication/call_01?first=reviewer-a&second=reviewer-b"
                    f"&token={token}"
                )
                connection.request("GET", path)
                response = connection.getresponse()
                body = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(body["comparison"]["decision"], "agreed")

                payload = json.dumps(
                    {
                        "first_annotator": "reviewer-a",
                        "second_annotator": "reviewer-b",
                        "adjudicator": "reviewer-c",
                        "segments": draft(source, "reviewer-a", "Salam")["segments"],
                    }
                )
                connection.request(
                    "POST",
                    f"/api/adjudication/call_01?token={token}",
                    body=payload,
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                body = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(body["file"], "gold/adjudicated/call_01.json")
                saved = json.loads(
                    (packet / "gold" / "adjudicated" / "call_01.json").read_text()
                )
                self.assertEqual(saved["review_status"], "adjudicated")
                self.assertEqual(saved["adjudication_audit"]["decision"], "agreed")

                connection.request("GET", f"/api/progress?token={token}")
                final_progress_response = connection.getresponse()
                final_progress = json.loads(final_progress_response.read())
                self.assertEqual(final_progress_response.status, 200)
                self.assertEqual(final_progress["adjudicated_count"], 1)
                self.assertEqual(final_progress["production_adjudicated_count"], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
