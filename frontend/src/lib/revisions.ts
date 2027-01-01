import { diffArrays } from "diff";
import { selectSpan } from "./dna";

// Keep exact text and UTF-16 offsets for the textarea, including whitespace.
const words = /[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*/gu;
const tokenize = (text: string) =>
  text.match(new RegExp(words.source + "|\\s+|.", "gu")) ?? [];
type Edit = { start: number; end: number; removed: string; added: string };

export function revisions(before: string, after: string) {
  // Bound work on unrelated documents. Never report a partial comparison.
  const parts = diffArrays(tokenize(before), tokenize(after), {
    maxEditLength: 800,
    timeout: 120,
  });
  if (!parts) return null;
  const edits: Edit[] = [];
  let offset = 0,
    added = 0,
    removed = 0;
  let edit: Edit | undefined;
  for (const part of parts) {
    const text = part.value.join("");
    if (!part.added && !part.removed) {
      offset += text.length;
      edit = undefined;
      continue;
    }
    if (!edit) {
      edit = { start: offset, end: offset, added: "", removed: "" };
      edits.push(edit);
    }
    const count = text.match(words)?.length ?? 0;
    if (part.added) {
      added += count;
      edit.added += text;
      offset += text.length;
      edit.end = offset;
    } else {
      removed += count;
      edit.removed += text;
    }
  }
  return { edits, added, removed };
}

export function bindRevisions(
  editor: HTMLTextAreaElement,
  sample: HTMLTextAreaElement,
) {
  const panel = document.querySelector<HTMLDetailsElement>("#revision-review")!;
  const get = (id: string) =>
    panel.querySelector<HTMLElement>("#revision-" + id)!;
  const text = get("text"),
    counts = get("counts"),
    controls = get("controls");
  const back = get("back") as HTMLButtonElement,
    next = get("next") as HTMLButtonElement;
  let timer: number | undefined;
  let edits: Edit[] = [],
    index = 0;
  function focusChange(i: number) {
    if (!edits[i]) return;
    index = i;
    back.disabled = i === 0;
    next.disabled = i === edits.length - 1;
    const current = text.children[i] as HTMLElement;
    text.querySelector("[aria-current]")?.removeAttribute("aria-current");
    current.setAttribute("aria-current", "true");
    get("position").textContent = "Change " + (i + 1) + " of " + edits.length;
    text.scrollTop = Math.max(0, current.offsetTop - text.clientHeight / 3);
  }
  function draw() {
    const result = revisions(sample.value, editor.value);
    if (!result) {
      counts.textContent =
        "Too many differences to display. Choose a closer revision or compare shorter excerpts.";
      return;
    }
    edits = result.edits;
    if (!edits.length) {
      counts.textContent = "The sample and draft are identical.";
      return;
    }
    const total = (n: number) => n + (n === 1 ? " word" : " words");
    counts.textContent =
      total(result.added) + " added · " + total(result.removed) + " removed";
    let offset = 0;
    for (const change of edits) {
      const group = document.createElement("span");
      for (const [tag, value] of [
        ["del", change.removed],
        ["ins", change.added],
      ] as const) {
        if (!value) continue;
        const node = document.createElement(tag);
        node.textContent = value
          .replace(/ /g, "·")
          .replace(/\t/g, "⇥")
          .replace(/\n/g, "↵\n");
        group.append(node);
      }
      text.append(editor.value.slice(offset, change.start), group);
      offset = change.end;
    }
    text.append(editor.value.slice(offset));
    controls.hidden = false;
    focusChange(0);
  }
  function refresh() {
    window.clearTimeout(timer);
    edits = [];
    text.replaceChildren();
    controls.hidden = true;
    counts.textContent = "";
    get("position").textContent = "";
    if (panel.hidden || !panel.open) return;
    timer = window.setTimeout(draw, 180);
  }
  panel.ontoggle = refresh;
  back.onclick = () => focusChange(index - 1);
  next.onclick = () => focusChange(index + 1);
  get("edit").onclick = () => {
    const edit = edits[index];
    if (!edit) return;
    selectSpan(editor, edit);
    editor.scrollIntoView({ block: "center" });
  };
  return {
    update(title: string | null) {
      panel.hidden = title === null;
      get("source").textContent = title ? title + " → Current draft" : "";
      refresh();
    },
    open() {
      panel.open = true;
    },
  };
}
