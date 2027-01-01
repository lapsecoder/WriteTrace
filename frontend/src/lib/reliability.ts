import evidence from "./benchmark-counts.json";
import { formatProbability, labelCopy } from "./format";
import type { AnalyzeResponse } from "./types";

export function isAbstention(r: AnalyzeResponse) {
  return (
    !r.evidence_sufficient ||
    r.decision === "abstain" ||
    r.status === "insufficient_evidence" ||
    r.label === "insufficient_evidence"
  );
}
export function reading(r: AnalyzeResponse) {
  if (isAbstention(r)) return "insufficient_evidence";
  if (r.mixed_low_confidence) return "mixed";
  return r.label;
}

export function reliability(r: AnalyzeResponse) {
  const label = reading(r);
  if (label === "insufficient_evidence") return null;
  const mixed = label === "mixed";
  const warning = r.warnings.some(
    (w) => !w.toLowerCase().startsWith("mixed/low confidence"),
  );
  const title = mixed
    ? "Undecided"
    : warning
      ? "Extra caution"
      : "Review in context";
  const advice = mixed
    ? "The score is too close to call. This does not imply a mixture of human and AI writing."
    : warning
      ? "Check the warnings for this text before interpreting its score. Even a strong score can be misleading."
      : label.endsWith("_machine")
        ? "Human writing can receive this label. Check drafts and revision history before making an authorship decision."
        : "AI writing can receive this label, especially after editing or paraphrasing. This score cannot verify human authorship.";
  const compatible =
    r.model_version === evidence.version &&
    r.model_name === evidence.model &&
    r.calibrator === evidence.calibrator &&
    r.threshold === evidence.threshold &&
    r.gate.min_words === evidence.minWords &&
    r.word_count >= evidence.minWords &&
    r.gate.mixed_band?.every((n, i) => n === evidence.mixed[i]) &&
    r.gate.mixed_band.length === 2 &&
    Object.hasOwn(evidence.sets.MAGE, label) &&
    label === r.label;
  const rows = compatible
    ? Object.entries(evidence.sets).map(([name, set]) => {
        const counts = set[label];
        const rate = (index: number) => ({
          count: counts[index]!,
          total: set.total[index]!,
          percent: formatProbability(counts[index]! / set.total[index]!),
        });
        return { name, human: rate(0), machine: rate(1) };
      })
    : [];
  const group = label.endsWith("_human") ? "machine" : "human";
  const mage = rows.find((row) => row.name === "MAGE");
  const hc3 = rows.find((row) => row.name === "HC3");
  const summary =
    mage && hc3
      ? `Among ${group === "machine" ? "AI-generated" : "human-written"} texts, ${mage[group].percent} in MAGE and ${hc3[group].percent} in HC3 received this label.`
      : "";
  return {
    title,
    advice,
    rows,
    summary,
    headline: labelCopy(label).headline,
    caution: mixed || warning,
  };
}
