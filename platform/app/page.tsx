import type { Metadata } from "next";
import benchmark from "../public/data/benchmark.json";
import ensemble from "../public/data/ensemble.json";
import goldBenchmark from "../public/data/gold-benchmark.json";
import privateCalibration from "../public/data/private-calibration.json";
import sounds2Benchmark from "../public/data/sounds_2_benchmark.json";
import sounds2Evaluation from "../public/data/sounds_2_evaluation.json";
import sounds2GoldEvaluation from "../public/data/sounds_2_gold_evaluation.json";
import goldModelLeaderboard from "../public/data/gold_model_leaderboard.json";
import {
  ModernCallDashboard,
  type ModernCallDashboardProps,
} from "./ModernCallDashboard";

export const metadata: Metadata = {
  title: "AzCall Intelligence — Pilot Audit",
  description:
    "Azərbaycan dilində mono 8 kHz call-center zəngləri üçün speaker-aware transkripsiya və keyfiyyət nəzarəti.",
};

export default function Home() {
  return (
    <ModernCallDashboard
      benchmark={benchmark}
      ensemble={ensemble}
      goldBenchmark={goldBenchmark}
      privateCalibration={privateCalibration}
      sounds2Benchmark={sounds2Benchmark as unknown as ModernCallDashboardProps["sounds2Benchmark"]}
      sounds2Evaluation={sounds2Evaluation as ModernCallDashboardProps["sounds2Evaluation"]}
      sounds2GoldEvaluation={sounds2GoldEvaluation as ModernCallDashboardProps["sounds2GoldEvaluation"]}
      goldModelLeaderboard={goldModelLeaderboard}
    />
  );
}
