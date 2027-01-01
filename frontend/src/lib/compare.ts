import { bindRevisions } from "./revisions";
import { readDocument } from "./documents";
import { MAX_TEXT_CHARS } from "./types";
import type { profile } from "./dna";
import {
  comparison,
  dimensions,
  eligible,
  MAX_SAMPLES,
  MIN_SAMPLE_WORDS,
  sample,
  type Sample,
} from "./style-profile";

type Reference = {
  text: string;
  name: string;
  stats: Sample | null;
  notice: string;
};
function reference(text = "", name = "", notice = ""): Reference {
  return { text, name, notice, stats: sample(text) };
}
const get = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;
const button = (id: string) => get<HTMLButtonElement>(id);
const fmt = (n: number) => n.toFixed(1);

export function bindComparison(editor: HTMLTextAreaElement) {
  const toggle = button("compare-toggle"),
    panel = get("references"),
    results = get("style-comparison");
  const input = get<HTMLTextAreaElement>("ref-input"),
    files = get<HTMLInputElement>("ref-files");
  const single = button("single-mode"),
    baseline = button("baseline-mode");
  const tabs = get("ref-tabs"),
    status = get("ref-status"),
    table = get("style-table"),
    rows = get("style-rows");
  const add = button("ref-add"),
    upload = button("ref-import");
  let refs = [reference()],
    active = 0,
    useBaseline = false,
    busy = false;
  let draft: Sample | null = null;
  let dna: ReturnType<typeof profile>;
  let snapshotNumber = 0;
  const snapshot = button("ref-snapshot");
  const review = bindRevisions(editor, input);
  const current = () => refs[active]!;
  function draw() {
    const valid = eligible(
      draft,
      refs.map((r) => r.stats),
    );
    const selected = current().stats;
    const title = current().name || "Sample " + (active + 1);
    snapshot.disabled =
      busy ||
      !draft ||
      (refs.length >= MAX_SAMPLES && refs.every((r) => r.text.trim()));
    review.update(
      !panel.hidden && !useBaseline && !!draft && !!selected && !busy
        ? title
        : null,
    );
    const summary = get("style-summary"),
      caution = get("style-caution");
    single.setAttribute("aria-pressed", String(!useBaseline));
    baseline.setAttribute("aria-pressed", String(useBaseline));
    baseline.textContent = "Personal baseline · " + valid.length + "/5";
    get("ref-count").textContent =
      Array.from(input.value).length > MAX_TEXT_CHARS
        ? "Over 30,000 characters"
        : (selected?.words ?? 0) + " words";
    get("comparison-key").hidden = true;
    table.hidden = true;
    rows.replaceChildren();
    caution.textContent = "";
    if (!draft) {
      summary.textContent =
        "Enter a draft of up to 30,000 characters in the main editor.";
      return;
    }
    if (useBaseline && (valid.length < 3 || draft.words < MIN_SAMPLE_WORDS)) {
      summary.textContent =
        "Use a draft of at least 50 words and three to five distinct reference samples of at least 50 words each. " +
        valid.length +
        " eligible so far.";
      return;
    }
    if (!useBaseline && !selected) {
      summary.textContent =
        "Add a reference sample of up to 30,000 characters to compare it with your draft.";
      return;
    }
    const sources = useBaseline ? valid : [selected!];
    const measures = comparison(draft, sources);
    if (useBaseline) {
      const available = measures.filter((m) => m.summary);
      const inside = available.filter(
        (m) => m.summary?.position === "Within",
      ).length;
      summary.textContent =
        inside +
        " of " +
        available.length +
        " measures fall within the range of your " +
        valid.length +
        " reference samples.";
      const ignored = refs.filter((r) => r.text.trim()).length - valid.length;
      if (ignored)
        caution.textContent =
          ignored + " short, invalid or duplicate sample(s) excluded.";
    } else {
      summary.textContent =
        "Draft (" +
        draft.words +
        " words) compared with " +
        title +
        " (" +
        selected!.words +
        " words).";
      if (draft.key === selected!.key)
        caution.textContent =
          "These texts match when case and spacing are ignored.";
      else if (Math.min(draft.words, selected!.words) < MIN_SAMPLE_WORDS)
        caution.textContent =
          "Short samples can give unstable comparisons. Aim for at least 50 words in each text.";
    }
    get("ref-heading").textContent = useBaseline
      ? "Median"
      : "Sample " + (active + 1);
    get("delta-heading").textContent = useBaseline
      ? "Sample range"
      : "Difference";
    for (const { key, value, summary: s } of measures) {
      const row = document.createElement("tr");
      const title = document.createElement("th");
      title.scope = "row";
      title.textContent = dimensions[key];
      row.append(title);
      let change = "—";
      if (s && value !== null) {
        const track = document.createElement("span");
        track.className = "style-track";
        track.setAttribute("aria-hidden", "true");
        const scale = Math.max(value, s.max) || 1;
        const percent = (n: number) => (100 * n) / scale + "%";
        track.style.setProperty("--draft", percent(value));
        track.style.setProperty("--low", percent(s.min));
        track.style.setProperty("--high", percent(s.max));
        for (const ref of sources) {
          const tick = document.createElement("i");
          tick.style.left = percent(ref.values[key]!);
          track.append(tick);
        }
        title.append(track);
        const diff = Number((value - s.median).toFixed(1));
        change = useBaseline
          ? fmt(s.min) + "–" + fmt(s.max) + " · " + s.position
          : (diff > 0 ? "+" : "") + fmt(diff);
        if (useBaseline && s.position !== "Within") row.className = "outside";
      }
      for (const [idx, content] of [
        value === null ? "—" : fmt(value),
        s ? fmt(s.median) : "—",
        change,
      ].entries()) {
        const cell = document.createElement("td");
        cell.textContent = content;
        cell.dataset.caption = [
          "Draft",
          get("ref-heading").textContent!,
          get("delta-heading").textContent!,
        ][idx]!;
        row.append(cell);
      }
      rows.append(row);
    }
    get("comparison-key").hidden = false;
    table.hidden = false;
  }
  function select(index: number) {
    active = index;
    const ref = current();
    input.value = ref.text;
    input.setSelectionRange(0, 0);
    input.scrollTop = 0;
    get("ref-name").textContent = ref.name || "Sample " + (index + 1);
    status.textContent = ref.notice;
    tabs.replaceChildren();
    refs.forEach((r, i) => {
      const item = document.createElement("button");
      item.type = "button";
      item.textContent = String(i + 1);
      item.setAttribute("aria-label", r.name || "Sample " + (i + 1));
      item.setAttribute("aria-pressed", String(i === active));
      item.disabled = busy;
      item.onclick = () => {
        select(i);
        (tabs.children[i] as HTMLElement).focus();
      };
      tabs.append(item);
    });
    input.readOnly = busy;
    add.disabled = busy || refs.length >= MAX_SAMPLES;
    upload.disabled =
      busy || (refs.every((r) => r.text.trim()) && refs.length >= MAX_SAMPLES);
    button("ref-remove").disabled = busy;
    draw();
  }
  function update(next: ReturnType<typeof profile>) {
    if (dna === next) return;
    dna = next;
    if (!panel.hidden) {
      draft = sample(editor.value, dna);
      draw();
    }
  }
  toggle.onclick = () => {
    panel.hidden = !panel.hidden;
    results.hidden = panel.hidden;
    get("dna").hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
    toggle.textContent = panel.hidden
      ? "Compare writing"
      : "Back to Writing DNA";
    if (!panel.hidden) {
      draft = sample(editor.value, dna);
      select(active);
      if (!editor.value.trim()) editor.focus();
      else input.focus();
    } else {
      draft = null;
      review.update(null);
    }
  };
  input.oninput = () => {
    refs[active] = reference(input.value, current().name);
    status.textContent = "";
    upload.disabled =
      refs.length >= MAX_SAMPLES && refs.every((r) => r.text.trim());
    draw();
  };
  snapshot.onclick = () => {
    if (snapshot.disabled) return;
    const free = refs.findIndex((r) => !r.text.trim());
    const index = free < 0 ? refs.length : free;
    refs[index] = reference(
      editor.value,
      "Draft snapshot " + ++snapshotNumber,
      "Captured in this tab. Edit the main draft to see changes below.",
    );
    useBaseline = false;
    select(index);
    review.open();
    editor.focus();
  };
  add.onclick = () => {
    refs.push(reference());
    select(refs.length - 1);
    input.focus();
  };
  button("ref-remove").onclick = () => {
    if (current().text && !confirm("Remove this reference sample?")) return;
    refs.splice(active, 1);
    if (!refs.length) refs.push(reference());
    select(Math.min(active, refs.length - 1));
  };
  single.onclick = () => {
    useBaseline = false;
    draw();
  };
  baseline.onclick = () => {
    useBaseline = true;
    draw();
  };
  let revision = 0;
  function reset() {
    revision++;
    busy = false;
    refs = [reference()];
    useBaseline = false;
    files.value = "";
    select(0);
  }
  button("ref-reset").onclick = () => {
    if (confirm("Clear all reference samples from this tab?")) reset();
  };
  window.addEventListener("pagehide", reset);
  upload.onclick = () => files.click();
  files.onchange = async () => {
    const batch = Array.from(files.files ?? []);
    files.value = "";
    if (!batch.length || busy) return;
    const filled = refs.filter((r) => r.text.trim());
    if (batch.length + filled.length > MAX_SAMPLES) {
      status.textContent =
        "Choose at most " + (MAX_SAMPLES - filled.length) + " more files.";
      return;
    }
    busy = true;
    const token = ++revision;
    select(active);
    const incoming: Reference[] = [];
    try {
      for (const file of batch) {
        status.textContent = "Reading " + file.name + " locally…";
        const { text, notice } = await readDocument(file);
        if (token !== revision) return;
        incoming.push(reference(text, file.name, notice));
      }
      refs = filled.concat(incoming);
      busy = false;
      useBaseline =
        eligible(
          draft,
          refs.map((r) => r.stats),
        ).length >= 3;
      select(filled.length);
    } catch {
      if (token !== revision) return;
      busy = false;
      select(active);
      status.textContent =
        "Could not read " +
        batch[incoming.length]!.name +
        ". No samples were imported. Check the format and file limits.";
    }
  };
  return update;
}
