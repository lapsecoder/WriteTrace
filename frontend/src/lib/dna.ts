import { MAX_TEXT_CHARS } from "./types";
type Span = { start: number; end: number };
type Entry = { label: string; count: number; hits: Span[] };
type Mode = "rhythm" | "vocabulary" | "marks" | "structure";
const segmenter = new Intl.Segmenter("en", { granularity: "sentence" });
const tokens = /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu;
const markNames: Record<string, string> = {
  ".": "Full stops",
  ",": "Commas",
  "?": "Questions",
  "!": "Exclamations",
  ":": "Colons",
  ";": "Semicolons",
  "—": "Em dashes",
  "–": "En dashes",
  "-": "Hyphens",
  "…": "Ellipses",
};
function tally(map: Map<string, Entry>, label: string, hit: Span) {
  const entry = map.get(label) ?? { label, count: 0, hits: [] };
  entry.hits.push(hit);
  entry.count++;
  map.set(label, entry);
}
const sorted = (m: Map<string, Entry>) =>
  [...m.values()].sort((a, b) => b.count - a.count);
export function profile(text: string) {
  const vocabulary = new Map<string, Entry>(),
    marks = new Map<string, Entry>();
  const rhythm: Entry[] = [],
    structure: Entry[] = [];
  for (const paragraph of text.matchAll(/[^\n]+/g)) {
    const count = paragraph[0].match(tokens)?.length ?? 0;
    if (!count) continue;
    structure.push({
      label: "Paragraph " + (structure.length + 1),
      count,
      hits: [
        { start: paragraph.index, end: paragraph.index + paragraph[0].length },
      ],
    });
  }
  let words = 0;
  for (const match of text.matchAll(tokens)) {
    words++;
    tally(vocabulary, match[0].toLowerCase(), {
      start: match.index,
      end: match.index + match[0].length,
    });
  }
  for (const match of text.matchAll(/[.,?!:;—–…-]/g)) {
    tally(marks, markNames[match[0]]!, {
      start: match.index,
      end: match.index + 1,
    });
  }
  for (const { segment, index } of segmenter.segment(text)) {
    const count = segment.match(tokens)?.length ?? 0;
    if (!count) continue;
    rhythm.push({
      label: "Sentence " + (rhythm.length + 1),
      count,
      hits: [
        {
          start: index + segment.search(/\S/),
          end: index + segment.trimEnd().length,
        },
      ],
    });
  }
  const mean = words / (rhythm.length || 1);
  const deviation = Math.sqrt(
    rhythm.reduce((sum, r) => sum + (r.count - mean) ** 2, 0) /
      (rhythm.length || 1),
  );
  return {
    words,
    unique: vocabulary.size,
    mean,
    deviation,
    rhythm,
    structure,
    vocabulary: sorted(vocabulary).filter(
      (v) => v.count > 1 && v.label.length >= 4,
    ),
    marks: sorted(marks),
  };
}

export function bindDNA(editor: HTMLTextAreaElement) {
  const root = document.querySelector<HTMLElement>("#dna")!;
  const get = (id: string) => root.querySelector<HTMLElement>("#" + id)!;
  const controls = root.querySelectorAll<HTMLButtonElement>("[data-mode]");
  const plot = get("plot"),
    note = get("dna-note"),
    pager = get("dna-pages");
  const back = get("dna-back") as HTMLButtonElement,
    next = get("dna-next") as HTMLButtonElement;
  let mode: Mode = "rhythm",
    page = 0;
  let data = profile("");
  function render() {
    controls.forEach((button) =>
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode)),
    );
    const entries = data[mode],
      isRhythm = mode === "rhythm",
      size = isRhythm ? 12 : 6;
    plot.className = isRhythm ? "bars" : "ranks";
    plot.replaceChildren();
    get("dna-selection").textContent = "";
    const slice = entries.slice(page * size, (page + 1) * size);
    const max = entries.reduce((n, e) => Math.max(n, e.count), 1);
    note.textContent =
      mode === "structure"
        ? "Words per paragraph, in document order. Each line break starts a new paragraph."
        : isRhythm
          ? "Each bar is a sentence. Select one to find it in your text."
          : mode === "vocabulary"
            ? entries.length
              ? "Repeated words of four or more characters. Select again to find the next use."
              : "No repeated words of four or more characters yet."
            : entries.length
              ? "Select a mark to cycle through its uses."
              : "No common punctuation marks found.";
    pager.hidden = entries.length <= size;
    back.disabled = page === 0;
    next.disabled = (page + 1) * size >= entries.length;
    get("dna-range").textContent =
      page * size +
      1 +
      "–" +
      (page * size + slice.length) +
      " of " +
      entries.length;
    for (const entry of slice) {
      const button = document.createElement("button");
      button.type = "button";
      const description =
        entry.label +
        " · " +
        entry.count +
        (isRhythm || mode === "structure" ? " words" : " occurrences");
      button.title = description;
      button.setAttribute("aria-label", description);
      button.style.setProperty("--fraction", (entry.count / max) * 100 + "%");
      const label = document.createElement("span");
      label.textContent = isRhythm ? String(entry.count) : entry.label;
      button.append(label);
      if (!isRhythm) button.append(String(entry.count));
      let cursor = 0;
      button.onclick = () => {
        const hit = entry.hits[cursor]!;
        plot.querySelector(".selected")?.classList.remove("selected");
        button.classList.add("selected");
        editor.focus({ preventScroll: true });
        editor.setSelectionRange(hit.start, hit.end);
        // Measure the wrapped prefix using an offscreen copy of the editor.
        const mirror = editor.cloneNode(false) as HTMLTextAreaElement;
        mirror.removeAttribute("id");
        mirror.removeAttribute("name");
        mirror.style.cssText =
          "position:fixed;visibility:hidden;top:0;min-height:0;height:0;overflow:hidden;width:" +
          editor.clientWidth +
          "px";
        mirror.value = editor.value.slice(0, hit.start) + "|";
        editor.after(mirror);
        editor.scrollTop = Math.max(
          0,
          mirror.scrollHeight - editor.clientHeight / 2,
        );
        mirror.remove();
        if (editor.getBoundingClientRect().bottom < 0)
          editor.scrollIntoView({ block: "center" });
        get("dna-selection").textContent =
          isRhythm || mode === "structure"
            ? description
            : entry.label + " · " + (cursor + 1) + " of " + entry.count;
        cursor = (cursor + 1) % entry.hits.length;
      };
      plot.append(button);
    }
  }
  controls.forEach(
    (button) =>
      (button.onclick = () => {
        mode = button.dataset.mode as Mode;
        page = 0;
        render();
      }),
  );
  back.onclick = () => {
    page--;
    render();
  };
  next.onclick = () => {
    page++;
    render();
  };
  let last: string | undefined;
  return () => {
    const text = editor.value;
    if (last === text) return data;
    last = text;
    const over = Array.from(text).length > MAX_TEXT_CHARS;
    data = profile(over ? "" : text);
    get("dna-empty").hidden = data.words > 0;
    get("dna-empty").textContent = over
      ? "Shorten your draft to 30,000 characters to explore it."
      : "Start writing or import a document to explore sentence rhythm, vocabulary and punctuation.";
    get("dna-content").hidden = !data.words;
    get("dna-variety").textContent =
      Math.round((data.unique * 100) / (data.words || 1)) + "%";
    get("dna-average").textContent = data.mean.toFixed(1);
    get("dna-spread").textContent = data.deviation.toFixed(1);
    get("dna-total").textContent = String(data.rhythm.length);
    page = 0;
    render();
    return data;
  };
}
