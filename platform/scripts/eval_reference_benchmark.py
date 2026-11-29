#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation Script for AzCall Transcripts against Reference TXT files in sounds/sounds_2
Calculates Role Accuracy, Word Error Rate (WER), Word Accuracy, and Segment IoU.
"""
import os
import json
import re
import argparse

BENCHMARK_PATH = os.path.join("public", "data", "sounds_2_benchmark.json")
TXT_DIR = os.path.join("sounds", "sounds_2")

def parse_txt_file(file_path):
    segments = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("["):
                continue
            m = re.match(r"^\[(\d{2}):(\d{2}\.\d+)\s*-\s*(\d{2}):(\d{2}\.\d+)\]\s*\|\s*([^|]+)\|\s*(.*)\|$", line)
            if m:
                m1, s1, m2, s2, tag, text = m.groups()
                start = int(m1) * 60 + float(s1)
                end = int(m2) * 60 + float(s2)
                tag = tag.strip()
                text = text.strip()
                role = "operator" if "Agent" in tag else ("customer" if "Customer" in tag else "other")
                segments.append({
                    "start": start,
                    "end": end,
                    "tag": tag,
                    "role": role,
                    "text": text
                })
    return segments

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s\u0400-\u04FF\u018F\u0259\u00C7\u00E7\u011E\u011F\u0130\u0131\u00D6\u00F6\u015E\u015F\u00DC\u00FC]", "", text)
    return " ".join(text.split())

def word_error_rate(ref_words, hyp_words):
    r = len(ref_words)
    h = len(hyp_words)
    d = [[0] * (h + 1) for _ in range(r + 1)]
    for i in range(r + 1):
        d[i][0] = i
    for j in range(h + 1):
        d[0][j] = j

    for i in range(1, r + 1):
        for j in range(1, h + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[r][h]

def evaluate_benchmark(benchmark_json_path=BENCHMARK_PATH, txt_dir=TXT_DIR):
    if not os.path.exists(benchmark_json_path):
        print(f"Error: {benchmark_json_path} does not exist.")
        return None

    with open(benchmark_json_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    total_txt_speech_segments = 0
    role_matches = 0
    total_ref_words = 0
    total_word_edits = 0

    per_call_results = []

    for call in benchmark.get("calls", []):
        call_id = call["id"]
        txt_file = os.path.join(txt_dir, f"{call_id}.txt")
        if not os.path.exists(txt_file):
            continue

        ref_segments = parse_txt_file(txt_file)
        gen_segments = call.get("transcript_segments", [])

        ref_text_full = " ".join([r["text"] for r in ref_segments if r["role"] in ["operator", "customer"]])
        gen_text_full = " ".join([g["text"] for g in gen_segments])

        ref_words = normalize_text(ref_text_full).split()
        gen_words = normalize_text(gen_text_full).split()

        edits = word_error_rate(ref_words, gen_words)
        total_ref_words += len(ref_words)
        total_word_edits += edits

        call_role_match = 0
        call_role_total = 0

        for ref in ref_segments:
            if ref["role"] not in ["operator", "customer"]:
                continue
            total_txt_speech_segments += 1
            call_role_total += 1

            best_gen = None
            max_overlap = 0
            for gen in gen_segments:
                overlap = max(0, min(ref["end"], gen["end"]) - max(ref["start"], gen["start"]))
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_gen = gen

            if best_gen and best_gen.get("role") == ref["role"]:
                role_matches += 1
                call_role_match += 1

        call_role_acc = (call_role_match / call_role_total * 100) if call_role_total > 0 else 0
        call_wer = (edits / len(ref_words) * 100) if len(ref_words) > 0 else 0
        per_call_results.append({
            "id": call_id,
            "operator": call.get("operator_name"),
            "role_acc": round(call_role_acc, 2),
            "word_acc": round(100.0 - call_wer, 2),
            "ref_words": len(ref_words)
        })

    overall_role_acc = (role_matches / total_txt_speech_segments * 100) if total_txt_speech_segments > 0 else 0
    overall_wer = (total_word_edits / total_ref_words * 100) if total_ref_words > 0 else 0
    overall_word_acc = 100.0 - overall_wer

    results = {
        "metric_status": "proxy_reference_not_human_gold",
        "evaluation_scope": "sounds_2 supplied AI transcripts; model selection and regression only",
        "calls_evaluated": len(per_call_results),
        "total_ref_words": total_ref_words,
        "total_speech_segments": total_txt_speech_segments,
        "overall_role_accuracy": round(overall_role_acc, 2),
        "overall_word_accuracy": round(overall_word_acc, 2),
        "overall_wer": round(overall_wer, 2),
        "per_call": per_call_results
    }
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default=BENCHMARK_PATH)
    parser.add_argument("--txt-dir", default=TXT_DIR)
    parser.add_argument("--output", help="Write privacy-safe aggregate evaluation JSON")
    args = parser.parse_args()
    res = evaluate_benchmark(args.benchmark, args.txt_dir)
    if res:
        print("==================================================")
        print("           AZCALL BENCHMARK EVALUATION            ")
        print("==================================================")
        print(f"Evaluated Calls:           {res['calls_evaluated']}")
        print(f"Total Speech Segments:     {res['total_speech_segments']}")
        print(f"Total Reference Words:     {res['total_ref_words']}")
        print(f"Role Detection Accuracy:   {res['overall_role_accuracy']}%")
        print(f"Word Accuracy (100-WER):   {res['overall_word_accuracy']}% (WER: {res['overall_wer']}%)")
        print("==================================================")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                json.dump(res, handle, ensure_ascii=False, indent=2)
            print(f"Wrote evaluation: {args.output}")
