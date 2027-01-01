import { it, expect, vi } from "vitest";
import { paragraphs, bindParagraphs } from "../src/lib/paragraphs";
import { profile } from "../src/lib/dna";

const long = "This " + "word ".repeat(23) + "ends.";
it("counts sentences per nonempty line and keeps the inclusive highlight boundary", () => {
  const text = "😀 First. Next!\n\n  " + long + "\n" + long.slice(5);
  const rows = paragraphs(text);
  expect(rows.map((r) => [r.count, r.sentences.length, r.long.length])).toEqual(
    [
      [2, 2, 0],
      [25, 1, 1],
      [24, 1, 0],
    ],
  );
  const span = rows[1]!.long[0]!.hits[0]!;
  expect(text.slice(span.start, span.end)).toBe(long);
});
it("points each repeat to its first match while preserving punctuation", () => {
  const rows = paragraphs("Café now!\n café    NOW! \nCafé now.\nCAFÉ now!");
  expect(rows.map((r) => r.duplicate)).toEqual([undefined, 1, undefined, 1]);
  expect(paragraphs("  \n...")).toEqual([]);
});
it("paginates, filters, treats HTML as text and selects the exact sentence", () => {
  document.body.innerHTML =
    '<textarea></textarea><button data-paragraph-review></button><dialog id="paragraphs"><button data-filter="all"></button><button data-filter="long"></button><button data-filter="repeats"></button><button id="paragraph-prev"></button><button id="paragraph-next"></button><span id="paragraph-range"></span><div id="passages"></div></dialog>';
  const editor = document.querySelector("textarea")!;
  editor.scrollIntoView = vi.fn();
  const dialog = document.querySelector("dialog")!;
  dialog.showModal = () => {
    dialog.open = true;
  };
  dialog.close = () => {
    dialog.open = false;
    dialog.dispatchEvent(new Event("close"));
  };
  const click = (selector: string) =>
    document.querySelector<HTMLButtonElement>(selector)!.click();
  editor.value = [
    "😀 Wait.",
    "<img src=x>",
    "One",
    "Two",
    "Three",
    "one",
    "Now. " + long,
  ].join("\n");
  bindParagraphs(editor, () => profile(editor.value));
  click("[data-paragraph-review]");
  expect(document.querySelectorAll("article")).toHaveLength(5);
  expect(document.querySelector("img")).toBeNull();
  click("#paragraph-next");
  expect(document.querySelectorAll("article")).toHaveLength(2);
  click("[data-filter=repeats]");
  expect(dialog.textContent).toContain("Repeats paragraph 3");
  click("[data-filter=long]");
  click(".long");
  expect(editor.value.slice(editor.selectionStart, editor.selectionEnd)).toBe(
    long,
  );
  expect(dialog.open).toBe(false);
  expect(dialog.textContent).not.toContain(long);
  editor.value = "New line";
  click("[data-paragraph-review]");
  click("[data-filter=repeats]");
  expect(dialog.textContent).toContain("No repeated paragraphs");
  editor.dispatchEvent(new Event("input"));
  expect(dialog.open).toBe(false);
  document.body.replaceChildren();
});
