import { profile } from "./dna";
import { MAX_TEXT_CHARS } from "./types";

export const MIN_SAMPLE_WORDS = 50;
export const MAX_SAMPLES = 5;
export const dimensions = {
  mean: "Words per sentence",
  variation: "Sentence length variation",
  variety: "Distinct words per 50 words",
  longWords: "Words of 7+ letters per 100 words",
  commas: "Commas per 100 words",
  questions: "Questions per 100 sentences",
} as const;
export type Dimension = keyof typeof dimensions;
type Values = Record<Dimension, number | null>;
export type Sample = {
  key: string;
  words: number;
  sentences: number;
  values: Values;
};

export function sample(
  text: string,
  dna?: ReturnType<typeof profile>,
): Sample | null {
  if (!text.trim() || Array.from(text).length > MAX_TEXT_CHARS) return null;
  const stats = dna ?? profile(text);
  if (!stats.words) return null;
  const tokens =
    text.toLowerCase().match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) ?? [];
  let distinct = 0;
  const windows = Math.floor(tokens.length / MIN_SAMPLE_WORDS);
  for (let i = 0; i < windows; i++) {
    const start = i * MIN_SAMPLE_WORDS;
    distinct += new Set(tokens.slice(start, start + MIN_SAMPLE_WORDS)).size;
  }
  const count = stats.rhythm.length;
  const questions = stats.rhythm.filter((s) => {
    const hit = s.hits[0]!;
    return /[?？]/.test(text.slice(hit.start, hit.end));
  }).length;
  return {
    key: text.normalize("NFC").trim().replace(/\s+/g, " ").toLowerCase(),
    words: stats.words,
    sentences: count,
    values: {
      mean: count ? stats.mean : null,
      variation: count > 1 ? stats.deviation : null,
      variety: windows ? distinct / windows : null,
      longWords:
        (100 *
          tokens.filter((t) => (t.match(/\p{L}/gu)?.length ?? 0) >= 7).length) /
        stats.words,
      commas:
        (100 * (stats.marks.find((m) => m.label === "Commas")?.count ?? 0)) /
        stats.words,
      questions: count ? (100 * questions) / count : null,
    },
  };
}

export function eligible(draft: Sample | null, samples: (Sample | null)[]) {
  const seen = new Set([draft?.key]);
  return samples.filter((s): s is Sample => {
    if (!s || s.words < MIN_SAMPLE_WORDS || seen.has(s.key)) return false;
    seen.add(s.key);
    return true;
  });
}

export function comparison(draft: Sample, refs: Sample[]) {
  return (Object.keys(dimensions) as Dimension[]).map((key) => {
    const values = refs
      .map((s) => s.values[key])
      .filter((v): v is number => v !== null)
      .sort((a, b) => a - b);
    const n = values.length;
    const value = draft.values[key];
    if (value === null || !n || n !== refs.length)
      return { key, value, summary: null };
    const median =
      (values[Math.floor((n - 1) / 2)]! + values[Math.floor(n / 2)]!) / 2;
    const min = values[0]!,
      max = values[n - 1]!;
    const position = value < min ? "Below" : value > max ? "Above" : "Within";
    return { key, value, summary: { median, min, max, position } };
  });
}
