import { bindComparison } from "./compare";
import { bindDNA, profile } from "./dna";
import { bindImport } from "./documents";
import { AnalyzeWorkspace } from "./workspace";
import { renderResult, isAbstention } from "./render-result";
import { labelCopy } from "./format";
import type { AnalyzeResponse } from "./types";

const words = (s: string) =>
  s.toLowerCase().match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) ?? [];
const sentences = (s: string) =>
  s
    .split(/[.!?。！？\n]+/)
    .map(words)
    .filter((a) => a.length);
export function metrics(text: string, analysis = profile(text)) {
  const tokens = words(text),
    n = tokens.length,
    count = analysis.rhythm.length;
  const syllables = tokens.reduce<number>(
    (sum, w) =>
      sum + Math.max(1, w.replace(/e$/, "").match(/[aeiouy]+/g)?.length ?? 0),
    0,
  );
  const score = 206.835 - (1.015 * n) / count - (84.6 * syllables) / n;
  return {
    sentences: count,
    unique: analysis.unique,
    time: n ? Math.ceil(n / 200) + " min" : "—",
    ease:
      n && !/[^\x00-\x7F]/.test(tokens.join("").replace(/’/g, ""))
        ? Math.max(0, Math.min(100, Math.round(score))) + "/100"
        : "—",
  };
}
export function summary(r: AnalyzeResponse) {
  return (
    r.word_count +
    " words · " +
    (isAbstention(r) ? "Insufficient evidence" : labelCopy(r.label).headline)
  );
}

const byId = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;
const find = (key: string) =>
  document.querySelector<HTMLElement>("[data-" + key + "]")!;
function historyPanel() {
  const key = "writetrace.summaries.v1",
    remember = byId<HTMLInputElement>("remember"),
    entries = byId("entries");
  function update(
    action: "load" | "erase" | "toggle" | "save",
    result?: AnalyzeResponse,
  ) {
    try {
      if (action === "toggle" && !remember.checked)
        localStorage.removeItem(key);
      const raw = localStorage.getItem(key);
      const saved: unknown = raw ? JSON.parse(raw) : [];
      const list: string[] = Array.isArray(saved)
        ? saved.filter((v) => typeof v === "string").slice(0, 10)
        : [];
      if (action === "erase") list.length = 0;
      if (result && raw !== null)
        list.unshift(new Date().toLocaleString() + " · " + summary(result));
      list.splice(10);
      if (
        (action === "toggle" && remember.checked) ||
        (raw !== null && action !== "load")
      )
        localStorage.setItem(key, JSON.stringify(list));
      remember.checked = localStorage.getItem(key) !== null;
      entries.textContent = list.length ? "" : "No saved analyses yet.";
      for (const line of list) {
        const li = document.createElement("li");
        li.textContent = line;
        entries.append(li);
      }
      byId<HTMLButtonElement>("erase").disabled = !list.length;
    } catch {
      entries.textContent =
        "History unavailable. Check browser storage settings.";
      remember.checked = false;
    }
  }
  remember.onchange = () => update("toggle");
  byId("erase").onclick = () => update("erase");
  byId("history").onclick = () => {
    update("load");
    byId<HTMLDialogElement>("past").showModal();
  };
  return (result: AnalyzeResponse) => update("save", result);
}

export function initDesk() {
  const textarea = byId<HTMLTextAreaElement>("text-input"),
    results = byId("results"),
    download = byId("download");
  const pdf = byId<HTMLButtonElement>("download-pdf");
  const tools = byId("export-tools");
  const status = byId("export-status");
  const save = historyPanel();
  const updateDNA = bindDNA(textarea);
  const compare = bindComparison(textarea);
  const setPending = bindImport(textarea);
  const refresh = () => {
    const dna = updateDNA();
    compare(dna);
    byId("dna-words").textContent = String(dna.words);
    for (const [id, value] of Object.entries(
      metrics(dna.words ? textarea.value : "", dna),
    )) {
      if (id !== "sentences") byId(id).textContent = String(value);
    }
    byId<HTMLButtonElement>("patterns").disabled = !textarea.value.trim();
  };
  const workspace = new AnalyzeWorkspace(
    {
      form: byId<HTMLFormElement>("analyze-form"),
      textarea,
      submit: byId<HTMLButtonElement>("analyze-submit"),
      counter: find("counter"),
      validation: find("validation"),
      status: find("status"),
      results,
      error: byId("error"),
      errorMessage: find("error-message"),
      errorDetail: find("error-detail"),
      example: byId<HTMLButtonElement>("load-example"),
      clear: byId<HTMLButtonElement>("clear-text"),
    },
    {
      onChange(state) {
        setPending(state.kind === "pending");
        refresh();
        byId("cancel").hidden = state.kind !== "pending";
        tools.hidden = state.kind !== "done";
        status.textContent = "";
        pdf.disabled = false;
        if (state.kind === "done") {
          results.replaceChildren(renderResult(state.result));
          results.scrollTop = 0;
          save(state.result);
          if (matchMedia("(max-width: 800px)").matches)
            results.parentElement?.scrollIntoView({ block: "start" });
        }
      },
    },
  );
  refresh();
  pdf.onclick = async () => {
    const snapshot = workspace.currentState;
    if (snapshot.kind !== "done" || pdf.disabled) return;
    pdf.disabled = true;
    status.textContent = "Preparing PDF in this browser…";
    try {
      const { createReport, reportStats } = await import("./pdf-report");
      if (workspace.currentState !== snapshot) return;
      const bytes = await createReport(
        snapshot.result,
        reportStats(updateDNA()),
      );
      if (workspace.currentState !== snapshot) return;
      const url = URL.createObjectURL(
        new Blob([new Uint8Array(bytes)], { type: "application/pdf" }),
      );
      const link = document.createElement("a");
      link.href = url;
      link.download =
        "WriteTrace-report-" + new Date().toISOString().slice(0, 10) + ".pdf";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      status.textContent = "PDF prepared. Your source text is excluded.";
    } catch {
      if (workspace.currentState === snapshot)
        status.textContent =
          "Could not create the PDF. Try again or save the HTML report.";
    } finally {
      if (workspace.currentState === snapshot) pdf.disabled = false;
    }
  };
  download.onclick = () => {
    const report = results.cloneNode(true) as HTMLElement;
    report.querySelectorAll("details").forEach((d) => (d.open = true));
    report.querySelectorAll(".sr-only").forEach((n) => n.remove());
    const url = URL.createObjectURL(
      new Blob(
        [
          '<!doctype html><meta charset="utf-8"><title>WriteTrace report</title><style>body{max-width:680px;margin:4em auto;padding:1em;font:16px/1.5 system-ui}dt,summary{font-weight:bold}li{border-top:1px solid #ccc}</style><h1>WriteTrace report</h1>',
          report.innerHTML,
        ],
        { type: "text/html" },
      ),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "WriteTrace-report.html";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  };
  for (const dialog of document.querySelectorAll("dialog")) {
    const close = document.createElement("button");
    close.textContent = "Close";
    close.className = "btn";
    close.onclick = () => dialog.close();
    dialog.append(close);
  }
  byId("cancel").onclick = () => {
    workspace.abort();
    textarea.focus();
  };
  window.addEventListener("pagehide", () => workspace.abort());
  byId("theme").onclick = () =>
    byId("theme").setAttribute(
      "aria-pressed",
      String(document.documentElement.classList.toggle("dark")),
    );
  byId("patterns").onclick = () => {
    const container = byId("passages");
    container.replaceChildren();
    for (const line of textarea.value.split(/\n+/).filter((s) => s.trim())) {
      const p = document.createElement("p");
      p.textContent = line;
      if (sentences(line).some((words) => words.length >= 25))
        p.className = "long";
      container.append(p);
    }
    byId<HTMLDialogElement>("paragraphs").showModal();
  };
}
