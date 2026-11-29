import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);
  return worker.fetch(new Request("http://localhost/", { headers: { accept: "text/html" } }), {
    ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) },
  }, { waitUntil() {}, passThroughOnException() {} });
}

test("server-renders the modern AzCall audio review workspace", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);
  const html = await response.text();
  assert.match(html, /AzCall Intelligence/);
  assert.match(html, /Səs keyfiyyəti/);
  assert.match(html, /Zənglər/);
  assert.match(html, /Sistemin əminliyi/);
  assert.match(html, /Pipeline/);
  assert.match(html, /Yeni səs/);
  assert.match(html, /18(?:<!-- -->)? səs hazırdır/);
  assert.match(html, /OPERATOR 1-CALL 1/);
  const sounds2 = JSON.parse(
    await readFile(new URL("../public/data/sounds_2_benchmark.json", import.meta.url), "utf8"),
  );
  assert.equal(sounds2.calls.length, 18);
  const renderedBands = sounds2.calls.map((call) =>
    call.selected_quality.score >= 0.72 ? "Yüksək əminlik" : "Orta əminlik",
  );
  assert.ok(new Set(renderedBands).size === 2, "both confidence bands should be represented");
  assert.match(html, /Yüksək əminlik/);
  assert.match(html, /Orta əminlik/);
  assert.match(html, /Gold dəqiqliyi deyil — bu səs üçün sistemin əminlik hesabıdır/);
  assert.match(html, /Səsi dinlə və transkripti yoxla/);
  assert.match(html, /Mətnə klikləyərək həmin saniyədən dinləyin/);
  assert.match(html, /Risk intervalı/);
  assert.match(html, /Nəticə əlavə diqqət tələb edir/);
  assert.doesNotMatch(html, /055\d{7}|077\d{7}|099\d{7}/);
});

test("public benchmark excludes transcript phrases and PII", async () => {
  const raw = await readFile(new URL("../public/data/benchmark.json", import.meta.url), "utf8");
  assert.doesNotMatch(raw, /"text"\s*:/i);
  assert.doesNotMatch(raw, /fatima|xuraman|aysel|rza|madina/i);
  assert.doesNotMatch(raw, /(?:055|077|099)\d{7}/);
  const benchmark = JSON.parse(raw);
  assert.equal(benchmark.schema_version, 4);
  assert.equal(benchmark.summary.review_region_count, 53);
  assert.equal(benchmark.summary.review_region_duration_sec, 211.02);
  assert.equal(benchmark.summary.selected_accepted, 0);
  assert.equal(benchmark.summary.selected_review_required, 9);
  assert.ok(benchmark.calls.every((call) => call.selected_quality.score >= 0.78));
  assert.ok(
    benchmark.calls.every((call) =>
      call.selected_quality.warnings.includes("ROLE_IDENTITY_UNVERIFIED"),
    ),
  );
  assert.ok(benchmark.calls.every((call) => Array.isArray(call.uncertainty_regions)));

  const consensusRaw = await readFile(new URL("../public/data/consensus.json", import.meta.url), "utf8");
  assert.doesNotMatch(consensusRaw, /"text"\s*:/i);
  assert.doesNotMatch(consensusRaw, /(?:055|077|099)\d{7}/);
  const consensus = JSON.parse(consensusRaw);
  assert.equal(consensus.schema_version, 2);
  assert.equal(consensus.summary.adaptive_selected_accepted, 0);
  assert.equal(consensus.summary.adaptive_selected_review, 9);
  assert.equal(consensus.summary.adaptive_quality_floor, 0.78);
  assert.equal(consensus.summary.fallback_calls, 1);
  assert.equal(consensus.summary.selected_domain_calls, 8);
  assert.equal(consensus.summary.selected_large_v3_calls, 1);
  assert.equal(consensus.summary.strict_consensus_accepted, 0);
  assert.equal(consensus.summary.numeric_exact_calls, 1);
  assert.equal(consensus.summary.domain_provisional_accepted, 0);
  assert.equal(consensus.summary.role_consensus_accepted, 0);
  assert.equal(consensus.summary.role_consensus_review, 9);
  assert.equal(consensus.summary.role_identity_verified_calls, 0);

  const ensembleRaw = await readFile(new URL("../public/data/ensemble.json", import.meta.url), "utf8");
  assert.doesNotMatch(ensembleRaw, /"text"\s*:/i);
  assert.doesNotMatch(ensembleRaw, /source_id|(?:055|077|099)\d{7}/i);
  const ensemble = JSON.parse(ensembleRaw);
  assert.equal(ensemble.schema_version, 2);
  assert.equal(ensemble.summary.call_count, 9);
  assert.equal(ensemble.summary.completed_without_provider_failure_count, 9);
  assert.equal(ensemble.summary.provider_failure_count, 0);
  assert.equal(ensemble.summary.human_gold_call_count, 0);
  assert.ok(ensemble.calls.every((call) => call.status === "review_required"));

  const goldBenchmarkRaw = await readFile(
    new URL("../public/data/gold-benchmark.json", import.meta.url),
    "utf8",
  );
  assert.doesNotMatch(goldBenchmarkRaw, /"text"\s*:/i);
  assert.doesNotMatch(goldBenchmarkRaw, /(?:055|077|099)\d{7}/);
  const goldBenchmark = JSON.parse(goldBenchmarkRaw);
  assert.equal(goldBenchmark.summary.dataset, "google/fleurs");
  assert.equal(goldBenchmark.summary.clip_count, 24);
  assert.equal(goldBenchmark.summary.reference_words, 349);
  assert.equal(goldBenchmark.selected.micro_wer, 0.063);
  assert.equal(goldBenchmark.selected.word_accuracy, 0.937);
  assert.equal(goldBenchmark.scope.private_transcripts_included, false);

  const calibrationRaw = await readFile(
    new URL("../public/data/private-calibration.json", import.meta.url),
    "utf8",
  );
  assert.doesNotMatch(calibrationRaw, /"text"\s*:/i);
  assert.doesNotMatch(calibrationRaw, /(?:055|077|099)\d{7}/);
  const calibration = JSON.parse(calibrationRaw);
  assert.equal(calibration.summary.clip_count, 30);
  assert.equal(calibration.summary.reference_words, 754);
  assert.equal(calibration.summary.reference_evaluation_tokens, 803);
  assert.equal(calibration.summary.status, "diagnostic_only");
  assert.equal(calibration.metrics.micro_word_accuracy, 0.696139477);
  assert.equal(calibration.metrics.micro_speaker_attributed_accuracy, 0.68);
  assert.equal(calibration.metrics.micro_numeric_accuracy, 0.7596);
  assert.equal(calibration.metrics.median_speaker_attributed_accuracy, 0.631);
  assert.equal(calibration.metrics.micro_non_overlap_word_accuracy, 0.6626794258);
  assert.equal(calibration.metrics.median_non_overlap_word_accuracy, 0.6548);
  assert.equal(calibration.metrics.micro_clear_speech_word_accuracy, 0.6674698795);
  assert.equal(calibration.metrics.median_clear_speech_word_accuracy, 0.6548);
  assert.equal(calibration.metrics.median_non_overlap_role_accuracy, 0.8959);
  assert.equal(calibration.summary.scored_audio_sec, 191.54);
  assert.equal(calibration.summary.coarse_timing_excluded_sec, 89.864);
  assert.equal(calibration.summary.precise_overlap_timing_call_count, 2);
  assert.equal(calibration.metrics.mean_overlap_word_accuracy, 0.436);
  assert.equal(calibration.metrics.mean_precise_overlap_recall, 1.0);
  assert.equal(calibration.metrics.mean_numeric_accuracy, 0.7818);
});
