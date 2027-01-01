import { describe, expect, it } from "vitest";
import { sample, comparison, eligible } from "../src/lib/style-profile";

describe("Writing comparisons", () => {
  it("excludes overlong and empty references", () => {
    expect(sample("😀".repeat(30000) + "A")).toBeNull();
    expect(sample("...")).toBeNull();
    expect(sample(" ")).toBeNull();
  });
  it("rejects duplicates, short samples and the draft from the baseline", () => {
    const text = "Blue skies, green hills. ".repeat(15);
    const draft = sample("Another draft with different words. ".repeat(12));
    const ref = sample(text);
    expect(
      eligible(draft, [
        draft,
        ref,
        sample(text.toUpperCase().replaceAll(" ", "\n")),
        null,
        sample("too short"),
      ]),
    ).toEqual([ref]);
  });
  it("uses complete fifty-word windows when estimating vocabulary", () => {
    const ref = sample(
      "one ".repeat(50) + "two three ".repeat(25) + "leftovers.",
    );
    expect(ref?.values.variety).toBe(1.5);
    expect(sample("one ".repeat(49))?.values.variety).toBeNull();
  });
  it("counts question sentences, long words and commas on the correct scales", () => {
    const ref = sample("Testing, really?? Yes indeed.");
    expect(ref?.values.questions).toBe(50);
    expect(ref?.values.commas).toBe(25);
    expect(ref?.values.longWords).toBe(25);
  });
  it("gives each sample equal weight and handles even-sized medians", () => {
    const draft = sample("One two three.")!;
    const refs = [
      "First.",
      "One two.",
      "One two three four. ".repeat(30),
      "One two three four five.",
    ].map((t) => sample(t)!);
    const row = comparison(draft, refs).find((m) => m.key === "mean");
    expect(row?.summary).toEqual({
      median: 3,
      min: 1,
      max: 5,
      position: "Within",
    });
  });
  it("does not treat missing variation as zero", () => {
    const refs = [sample("One sentence.")!, sample("Two. Sentences.")!];
    expect(
      comparison(sample("One. Two.")!, refs).find((m) => m.key === "variation")
        ?.summary,
    ).toBeNull();
  });
  it("identifies the direction of a change and includes boundary values", () => {
    const ref = sample("One two.")!;
    for (const [text, expected] of [
      ["One.", "Below"],
      ["Two words.", "Within"],
      ["Three words here.", "Above"],
    ] as const) {
      expect(comparison(sample(text)!, [ref])[0]?.summary?.position).toBe(
        expected,
      );
    }
  });
});
