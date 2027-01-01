import {
  PDFDocument,
  StandardFonts,
  rgb,
  type PDFPage,
  type PDFFont,
} from "pdf-lib";
import {
  labelCopy,
  formatProbability,
  formatFeatureValue,
  formatSigned,
  formatCount,
} from "./format";
import { isAbstention, reading, reliability } from "./reliability";
import type { AnalyzeResponse } from "./types";
import type { profile } from "./dna";

// Only anonymous aggregates cross the export boundary. No source words or file metadata.
export function reportStats(dna: ReturnType<typeof profile>) {
  const counts = dna.rhythm.map((s) => s.count);
  const bins = Math.min(counts.length, 36);
  const bars = Array.from({ length: bins }, (_, i) => {
    const part = counts.slice(
      Math.floor((i * counts.length) / bins),
      Math.floor(((i + 1) * counts.length) / bins),
    );
    return part.reduce((n, v) => n + v, 0) / part.length;
  });
  return {
    bars,
    sentences: counts.length,
    mean: dna.mean,
    spread: dna.deviation,
    variety: dna.words ? dna.unique / dna.words : null,
    paragraphs: dna.structure.length,
  };
}

const ink = rgb(0.105, 0.09, 0.07),
  muted = rgb(0.35, 0.31, 0.27),
  red = rgb(0.55, 0.18, 0.15),
  green = rgb(0.22, 0.36, 0.31),
  rule = rgb(0.81, 0.78, 0.71),
  paper = rgb(0.978, 0.968, 0.935);
const W = 595,
  H = 842,
  L = 44,
  R = W - L,
  span = R - L,
  bottom = 776;

export async function createReport(
  r: AnalyzeResponse,
  dna: ReturnType<typeof reportStats>,
  date = new Date(),
) {
  const doc = await PDFDocument.create();
  doc.setTitle("WriteTrace | Writing analysis");
  doc.setCreator("WriteTrace");
  doc.setCreationDate(date);
  const [serif, bold, sans, mono] = (await Promise.all(
    [
      StandardFonts.TimesRoman,
      StandardFonts.TimesRomanBold,
      StandardFonts.Helvetica,
      StandardFonts.Courier,
    ].map((f) => doc.embedFont(f)),
  )) as [PDFFont, PDFFont, PDFFont, PDFFont];
  const allowed = new Set(sans.getCharacterSet());
  const clean = (s: string) =>
    Array.from(s.replace(/\s+/g, " ").trim(), (c) =>
      allowed.has(c.codePointAt(0)!) ? c : "?",
    ).join("");
  let page: PDFPage,
    y = 0;
  function text(
    s: string,
    x: number,
    top: number,
    size = 11,
    font = sans,
    color = ink,
  ) {
    page.drawText(clean(s), { x, y: H - top - size, font, size, color });
  }
  function right(s: string, top: number, size = 9, font = mono, color = muted) {
    text(s, R - font.widthOfTextAtSize(clean(s), size), top, size, font, color);
  }
  function line(top: number, color = rule) {
    page.drawLine({
      start: { x: L, y: H - top },
      end: { x: R, y: H - top },
      thickness: 0.65,
      color,
    });
  }
  function rect(
    x: number,
    top: number,
    width: number,
    height: number,
    color = paper,
  ) {
    if (width > 0 && height > 0)
      page.drawRectangle({ x, y: H - top - height, width, height, color });
  }
  function start() {
    page = doc.addPage([W, H]);
    rect(0, 0, W, 6, red);
    text("WriteTrace", L, 27, 21, bold);
    right("WRITING ANALYSIS   /   " + date.toISOString().slice(0, 10), 36);
    line(60, ink);
    line(63);
    y = 83;
  }
  function room(n: number) {
    if (y + n > bottom) start();
  }
  function wrap(s: string, font: PDFFont, size: number, width = span) {
    const rows: string[] = [];
    let row = "";
    for (let word of clean(s).split(" ")) {
      if (row && font.widthOfTextAtSize(row + " " + word, size) > width) {
        rows.push(row);
        row = "";
      }
      while (font.widthOfTextAtSize(word, size) > width) {
        let n = Math.min(word.length, Math.floor(width / size));
        while (n > 1 && font.widthOfTextAtSize(word.slice(0, n), size) > width)
          n--;
        rows.push(word.slice(0, n));
        word = word.slice(n);
      }
      row += (row ? " " : "") + word;
    }
    if (row) rows.push(row);
    return rows;
  }
  function paragraph(s: string, size = 11, font = sans, color = muted) {
    for (const row of wrap(s, font, size)) {
      room(size + 5);
      text(row, L, y, size, font, color);
      y += size + 5;
    }
  }
  function section(label: string) {
    room(60);
    line(y);
    y += 12;
    text(label, L, y, 10, mono, red);
    y += 23;
  }
  start();
  const abstain = isAbstention(r);
  const copy = labelCopy(reading(r));
  text("01   /   DOCUMENT READING", L, y, 10, mono, red);
  right(
    formatCount(r.word_count) +
      " words   /   " +
      formatCount(r.text_length.characters) +
      " characters",
    y,
  );
  y += 20;
  text(copy.headline, L, y, 31, bold);
  y += 43;
  paragraph(
    abstain
      ? "The submission did not meet the evidence requirement. No authorship estimate is reported."
      : copy.gloss,
    13,
    serif,
    ink,
  );
  y += 13;
  if (!abstain) {
    text(
      "Human-written   " + formatProbability(r.human_probability),
      L,
      y,
      11,
      sans,
      green,
    );
    right(
      formatProbability(r.machine_probability) + "   Machine-generated",
      y,
      11,
      sans,
      red,
    );
    y += 21;
    const split = span * Math.max(0, Math.min(1, r.human_probability));
    rect(L, y, split, 8, green);
    rect(L + split, y, span - split, 8, red);
    y += 18;
    paragraph(
      "These probabilities describe the whole document. They do not measure how much of it was written by AI.",
      10,
    );
    y += 12;
  }
  section("02   /   WRITING DNA");
  right(
    dna.paragraphs + (dna.paragraphs === 1 ? " paragraph" : " paragraphs"),
    y - 23,
  );
  rect(L, y, span, 58);
  const stats = [
    ["Sentences", String(dna.sentences)],
    ["Words / sentence", dna.mean.toFixed(1)],
    ["Length variation", dna.spread.toFixed(1)],
    ["Unique word ratio", formatProbability(dna.variety)],
  ] as const;
  stats.forEach(([name, value], i) => {
    const x = L + 12 + (i * span) / 4;
    text(name, x, y + 8, 9, sans, muted);
    text(value, x, y + 22, 19, bold);
  });
  y += 72;
  if (dna.bars.length) {
    const peak = Math.max(...dna.bars, 1);
    const stride = Math.min(60, span / dna.bars.length);
    text("Sentence rhythm", L, y, 13, bold);
    right(
      dna.sentences > 36 ? "AVERAGES ACROSS 36 GROUPS" : "WORDS PER SENTENCE",
      y + 3,
    );
    y += 38;
    dna.bars.forEach((value, i) => {
      const height = (value / peak) * 50;
      const x = L + i * stride;
      const top = y + 50 - height;
      rect(x, top, stride * 0.72, height, green);
      const valueLabel = dna.sentences > 36 ? value.toFixed(1) : String(value);
      if (sans.widthOfTextAtSize(valueLabel, 9) < stride - 2)
        text(valueLabel, x, top - 13, 9, sans, muted);
    });
    y += 50;
    line(y);
    y += 8;
    paragraph(
      "Bars follow the text in reading order. Length variation is the standard deviation in words. The unique word ratio ignores case. Browser and model counts can differ.",
      10,
    );
    y += 15;
  }
  const warnings = [...new Set(r.warnings)].filter(
    (w) =>
      !abstain || !/^(insufficient evidence|mixed\/low confidence)/i.test(w),
  );
  section("03   /   INTERPRETATION");
  const context = reliability(r);
  if (context) {
    paragraph(context.title + " — " + context.advice, 11, serif, ink);
    if (context.summary) paragraph(context.summary + " These group rates do not measure individual error risk.", 10);
    y += 6;
  }
  paragraph(r.disclaimer, 12, serif, ink);
  y += 6;
  for (const warning of warnings) {
    paragraph(warning, 10, sans, red);
    y += 5;
  }
  paragraph(
    "Use this report alongside other evidence. Editing, paraphrasing and unfamiliar writing styles can lead to errors.",
    10,
  );
  y += 14;
  room(52);
  line(y);
  y += 10;
  paragraph(
    "Model   " +
      r.model_name +
      "   /   " +
      r.model_version +
      "     ·     Calibration   " +
      r.calibrator,
    9,
    mono,
  );
  paragraph(
    "Decision threshold   " +
      r.threshold +
      "     ·     Minimum words   " +
      (r.gate.min_words ?? "none"),
    9,
    mono,
  );
  if (!abstain && r.signals.length) {
    start();
    text("04   /   MODEL EVIDENCE", L, y, 10, mono, red);
    y += 18;
    text("Stylistic signals", L, y, 25, bold);
    y += 35;
    paragraph(
      "Each shift compares one observed feature with its training median. Positive shifts favour machine writing and negative shifts favour human writing. They do not add up to the final score.",
      11,
      serif,
    );
    y += 9;
    const largest = Math.max(
      0.0001,
      ...r.signals.map((s) => Math.abs(s.contribution)),
    );
    for (const [i, s] of r.signals.entries()) {
      const heading = String(i + 1).padStart(2, "0") + "   " + s.label;
      const detail =
        "Observed " +
        formatFeatureValue(s.value) +
        "    /    Median " +
        formatFeatureValue(s.reference_median) +
        "    /    Shift " +
        formatSigned(s.contribution);
      const height =
        36 +
        wrap(heading, bold, 12).length * 17 +
        wrap(s.interpretation, sans, 10).length * 15;
      room(height);
      line(y);
      y += 7;
      paragraph(heading, 12, bold, ink);
      const width = (Math.abs(s.contribution) / largest) * 80;
      const centre = R - 80;
      rect(centre - 80, y + 3, 160, 5, paper);
      rect(
        centre - (s.contribution < 0 ? width : 0),
        y + 3,
        width,
        5,
        s.contribution < 0 ? green : red,
      );
      rect(centre, y + 1, 0.7, 9, muted);
      paragraph(
        detail,
        9,
        mono,
        s.direction === "human"
          ? green
          : s.direction === "machine"
            ? red
            : muted,
      );
      paragraph(s.interpretation, 10);
      y += 8;
    }
    for (const caveat of new Set(
      r.signals.map((s) => s.caveat).filter(Boolean),
    )) {
      paragraph(caveat, 10, serif);
    }
  }
  const pages = doc.getPages();
  pages.forEach((p, i) => {
    page = p;
    line(792);
    text(
      "Statistical estimate only. This report cannot establish authorship.",
      L,
      802,
      9,
      serif,
      muted,
    );
    right(i + 1 + " / " + pages.length, 802);
  });
  return doc.save();
}
