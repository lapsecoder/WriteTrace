import { it, expect, vi } from "vitest";
import { revisions, bindRevisions } from "../src/lib/revisions";

it("counts replacements and preserves UTF-16 selection offsets", () => {
  const draft = "😀 That's bright. Try again!";
  const result = revisions("😀 That's dark. Try again.", draft)!;
  expect(result).toMatchObject({ added: 1, removed: 1 });
  expect(result.edits.map((e) => draft.slice(e.start, e.end))).toEqual([
    "bright",
    "!",
  ]);
  expect(result.edits[0]?.removed).toBe("dark");
});

it("reconstructs either draft including blank lines and repeated tokens", () => {
  for (const [before, after] of [
    ["one two three", "one three"],
    ["", "Hello"],
    ["Hi", ""],
    ["A   b\tc.", "A\n\nb c!"],
    ["a a a a b", "b a a a a"],
    ["नमस्ते worlds", "नमस्ते world"],
    ["We’re here.", "We're here."],
  ] as const) {
    let restored = after;
    for (const e of revisions(before, after)!.edits.reverse()) {
      expect(after.slice(e.start, e.end)).toBe(e.added);
      restored = restored.slice(0, e.start) + e.removed + restored.slice(e.end);
    }
    expect(restored).toBe(before);
  }
});

it("distinguishes spacing from changed words and unchanged samples", () => {
  expect(revisions("Hi", "Hi")).toEqual({ added: 0, removed: 0, edits: [] });
  expect(revisions("a b", "a\nb")!).toMatchObject({
    added: 0,
    removed: 0,
    edits: [{ added: "\n", removed: " " }],
  });
});

it("bounds unrelated comparisons and still handles large similar drafts", () => {
  expect(revisions("a ".repeat(14000), "z ".repeat(14000))).toBeNull();
  expect(
    revisions("a ".repeat(14000) + "end", "a ".repeat(14000) + "done")?.added,
  ).toBe(1);
});

it("navigates changes safely and clears rendered and pending reviews", () => {
  vi.useFakeTimers();
  try {
    document.body.innerHTML =
      '<textarea></textarea><textarea></textarea><details open id="revision-review">' +
      [
        "text",
        "counts",
        "controls",
        "back",
        "next",
        "edit",
        "position",
        "source",
      ]
        .map((k) => '<div id="revision-' + k + '"></div>')
        .join("") +
      "</details>";
    const [editor, sample] = Array.from(
      document.querySelectorAll("textarea"),
    ) as [HTMLTextAreaElement, HTMLTextAreaElement];
    const get = (key: string) => document.getElementById("revision-" + key)!;
    editor.scrollIntoView = vi.fn();
    editor.value = "<img> New choice!";
    sample.value = "<img> Old choice.";
    const view = bindRevisions(editor, sample);
    view.update("<img>");
    vi.advanceTimersByTime(200);
    expect(document.querySelector("img")).toBeNull();
    expect(get("text").querySelector("del")?.textContent).toBe("Old");
    get("next").click();
    get("edit").click();
    expect(editor.value.slice(editor.selectionStart, editor.selectionEnd)).toBe(
      "!",
    );
    get("back").click();
    expect(get("position").textContent).toBe("Change 1 of 2");
    view.update("New sample");
    view.update(null);
    vi.advanceTimersByTime(200);
    expect(get("text").textContent).toBe("");
    expect(get("source").textContent).toBe("");
    expect(get("review").hidden).toBe(true);
  } finally {
    document.body.replaceChildren();
    vi.useRealTimers();
  }
});
