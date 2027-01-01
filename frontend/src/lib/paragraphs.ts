import { profile, selectSpan } from "./dna";

export function paragraphs(text: string, data = profile(text)) {
  const first = new Map<string, number>();
  let cursor = 0;
  return data.structure.map(({ count, hits }, i) => {
    const span = hits[0]!;
    const key = text
      .slice(span.start, span.end)
      .trim()
      .replace(/\s+/gu, " ")
      .toLowerCase();
    const duplicate = first.get(key);
    if (!duplicate) first.set(key, i + 1);
    const start = cursor;
    while (
      cursor < data.rhythm.length &&
      data.rhythm[cursor]!.hits[0]!.start < span.end
    )
      cursor++;
    const sentences = data.rhythm.slice(start, cursor);
    const long = sentences.filter((s) => s.count >= 25);
    return { number: i + 1, span, count, duplicate, sentences, long };
  });
}

export function bindParagraphs(
  editor: HTMLTextAreaElement,
  current: () => ReturnType<typeof profile>,
) {
  const dialog = document.querySelector<HTMLDialogElement>("#paragraphs")!;
  const list = dialog.querySelector<HTMLElement>("#passages")!;
  const status = dialog.querySelector<HTMLElement>("#paragraph-range")!;
  const filters = dialog.querySelectorAll<HTMLButtonElement>("[data-filter]");
  const prev = dialog.querySelector<HTMLButtonElement>("#paragraph-prev")!;
  const next = dialog.querySelector<HTMLButtonElement>("#paragraph-next")!;
  const size = 5;
  let rows: ReturnType<typeof paragraphs> = [],
    page = 0,
    filter = "all";
  function jump(span: { start: number; end: number }) {
    dialog.close();
    selectSpan(editor, span);
    editor.scrollIntoView({ block: "center" });
  }
  function render() {
    const groups = {
      all: rows,
      long: rows.filter((r) => r.long.length),
      repeats: rows.filter((r) => r.duplicate),
    };
    for (const button of filters) {
      const key = button.dataset.filter as keyof typeof groups;
      button.setAttribute("aria-pressed", String(key === filter));
      button.textContent =
        { all: "All", long: "Long sentences", repeats: "Repeats" }[key] +
        " (" +
        groups[key].length +
        ")";
    }
    const shown = groups[filter as keyof typeof groups];
    const from = page * size;
    prev.disabled = page === 0;
    next.disabled = from + size >= shown.length;
    prev.hidden = next.hidden = shown.length <= size;
    status.textContent = shown.length
      ? `Showing ${from + 1}–${Math.min(from + size, shown.length)} of ${shown.length} ${shown.length === 1 ? "paragraph" : "paragraphs"}`
      : filter === "long"
        ? "No sentences of 25 words or more."
        : "No repeated paragraphs.";
    list.replaceChildren();
    for (const r of shown.slice(from, from + size)) {
      const item = document.createElement("article");
      const title = document.createElement("button");
      title.type = "button";
      title.textContent = "Edit paragraph " + r.number;
      title.onclick = () => jump(r.span);
      const stats = document.createElement("p");
      const n = r.sentences.length;
      stats.textContent =
        r.count +
        (r.count === 1 ? " word" : " words") +
        " · " +
        n +
        (n === 1 ? " sentence" : " sentences") +
        (n > 1 ? " · " + (r.count / n).toFixed(1) + " words per sentence" : "");
      item.append(title, stats);
      if (r.duplicate) {
        const original = document.createElement("button");
        original.type = "button";
        original.textContent =
          "Repeats paragraph " + r.duplicate + " · View original";
        original.onclick = () => jump(rows[r.duplicate! - 1]!.span);
        item.append(original);
      }
      const body = document.createElement("p");
      let pos = r.span.start;
      for (const sentence of r.long) {
        const hit = sentence.hits[0]!;
        const mark = document.createElement("button");
        mark.type = "button";
        mark.className = "long";
        mark.title = "Edit sentence · " + sentence.count + " words";
        mark.textContent = editor.value.slice(hit.start, hit.end);
        mark.onclick = () => jump(hit);
        body.append(editor.value.slice(pos, hit.start), mark);
        pos = hit.end;
      }
      body.append(editor.value.slice(pos, r.span.end));
      item.append(body);
      list.append(item);
    }
    dialog.scrollTop = 0;
  }
  for (const button of filters)
    button.onclick = () => {
      filter = button.dataset.filter!;
      page = 0;
      render();
    };
  prev.onclick = () => {
    page--;
    render();
  };
  next.onclick = () => {
    page++;
    render();
  };
  const clear = () => {
    rows = [];
    list.replaceChildren();
  };
  dialog.addEventListener("close", () => {
    if (!dialog.open) clear();
  });
  editor.addEventListener("input", () => {
    if (dialog.open) dialog.close();
    clear();
  });
  for (const button of document.querySelectorAll<HTMLButtonElement>(
    "[data-paragraph-review]",
  )) {
    button.onclick = () => {
      rows = paragraphs(editor.value, current());
      if (!rows.length) return;
      page = 0;
      filter = "all";
      render();
      dialog.showModal();
    };
  }
}
