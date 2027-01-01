import { MAX_TEXT_CHARS } from "./types";

const MB = 1024 * 1024;
class ImportError extends Error {}

function decode(bytes: Uint8Array) {
  const utf16 =
    bytes[0] === 255 && bytes[1] === 254
      ? "utf-16le"
      : bytes[0] === 254 && bytes[1] === 255
        ? "utf-16be"
        : "utf-8";
  const text = new TextDecoder(utf16, { fatal: true }).decode(bytes);
  if (text.includes("\0"))
    throw new ImportError("Choose a plain text file saved as UTF-8.");
  return text;
}

export async function docxText(bytes: Uint8Array) {
  const { unzipSync } = await import("fflate");
  const path = "word/document.xml";
  let seen = false;
  const xml = unzipSync(bytes, {
    filter(entry) {
      if (entry.name !== path) return false;
      if (seen || entry.originalSize > 8 * MB)
        throw new ImportError(
          "This Word document is too complex. Export it as plain text.",
        );
      seen = true;
      return true;
    },
  })[path];
  if (!xml)
    throw new ImportError("Missing Word document body. Choose a .docx file.");
  const source = decode(xml);
  if (/<!DOCTYPE/i.test(source))
    throw new ImportError("Unsupported Word document structure.");
  const doc = new DOMParser().parseFromString(source, "application/xml");
  const body = doc.getElementsByTagNameNS("*", "body")[0];
  if (!body || doc.querySelector("parsererror"))
    throw new ImportError("Could not read the Word document body.");
  const parts: string[] = [];
  for (const el of body.getElementsByTagNameNS("*", "p")) {
    const runs: string[] = [];
    for (const node of el.getElementsByTagNameNS(el.namespaceURI, "*")) {
      if (node.localName === "t") runs.push(node.textContent ?? "");
      else if (node.localName === "tab") runs.push("\t");
      else if (["br", "cr"].includes(node.localName)) runs.push("\n");
    }
    parts.push(runs.join(""));
  }
  return parts.join("\n\n");
}

async function pdfText(bytes: Uint8Array) {
  const [pdf, worker] = await Promise.all([
    import("pdfjs-dist"),
    import("pdfjs-dist/build/pdf.worker.min.mjs?url"),
  ]);
  pdf.GlobalWorkerOptions.workerSrc = worker.default;
  const task = pdf.getDocument({
    data: bytes,
    useWorkerFetch: false,
    disableFontFace: true,
  });
  try {
    const doc = await task.promise;
    if (doc.numPages > 100)
      throw new ImportError("Choose a PDF with at most 100 pages.");
    const pages: string[] = [];
    let skipped = 0,
      length = 0;
    for (let i = 1; i <= doc.numPages; i++) {
      const page = await doc.getPage(i);
      const content = await page.getTextContent();
      let text = "";
      for (const item of content.items) {
        if (!("str" in item)) continue;
        if (
          item.str &&
          text &&
          !/\s$/.test(text) &&
          !/^[\s.,;:!?)]/.test(item.str)
        )
          text += " ";
        text += item.str;
        if (item.hasEOL) text += "\n";
      }
      page.cleanup();
      if (!text.trim()) {
        skipped++;
        continue;
      }
      length += text.length;
      if (length > MAX_TEXT_CHARS * 2) throw tooLong();
      pages.push(text.trim());
    }
    if (!pages.length)
      throw new ImportError(
        "No selectable text found. Scanned PDFs need OCR before import.",
      );
    return {
      text: pages.join("\n\n"),
      notice: skipped
        ? skipped + " page(s) had no readable text. Review the import."
        : "Review the PDF line breaks and reading order.",
    };
  } catch (error) {
    if (error instanceof Error && error.name === "PasswordException")
      throw new ImportError("Choose an unlocked PDF.");
    throw error;
  } finally {
    await task.destroy();
  }
}

const tooLong = () =>
  new ImportError(
    "This document exceeds 30,000 characters. Import a shorter excerpt.",
  );
export async function readDocument(file: File) {
  if (file.size > 10 * MB) throw new ImportError("Choose a file up to 10 MB.");
  const ext = /\.(pdf|docx|txt|md|markdown)$/i
    .exec(file.name)?.[1]
    ?.toLowerCase();
  if (!ext) throw new ImportError("Choose a PDF, DOCX, TXT or Markdown file.");
  const bytes = new Uint8Array(await file.arrayBuffer());
  const result =
    ext === "pdf"
      ? await pdfText(bytes)
      : {
          text: ext === "docx" ? await docxText(bytes) : decode(bytes),
          notice: ext === "docx" ? "Review the imported document body." : "",
        };
  result.text = result.text.replace(/\r\n?/g, "\n");
  if (!result.text.trim())
    throw new ImportError("The file contains no readable text.");
  if (Array.from(result.text).length > MAX_TEXT_CHARS) throw tooLong();
  return result;
}

export function bindImport(editor: HTMLTextAreaElement) {
  const button = document.querySelector<HTMLButtonElement>("#import-file")!;
  const picker = document.querySelector<HTMLInputElement>("#document-file")!;
  const message = document.querySelector<HTMLElement>("#import-status")!;
  let busy = false,
    revision = 0;
  const invalidate = () => {
    revision++;
    message.textContent = "";
  };
  editor.addEventListener("input", invalidate);
  for (const id of ["clear-text", "load-example", "analyze-submit"])
    document.getElementById(id)?.addEventListener("click", invalidate);
  button.onclick = () => picker.click();
  async function load(files: FileList) {
    if (busy || editor.readOnly || !files.length) return;
    if (files.length !== 1) {
      message.textContent = "Import one document at a time.";
      return;
    }
    const file = files[0]!;
    const ticket = ++revision;
    const original = editor.value;
    busy = true;
    button.disabled = true;
    message.textContent = "Reading document locally…";
    try {
      const { text, notice } = await readDocument(file);
      if (ticket !== revision || editor.value !== original || editor.readOnly)
        return;
      if (
        original &&
        !window.confirm("Replace the current draft with this document?")
      ) {
        message.textContent = "Import cancelled. Your draft is unchanged.";
        return;
      }
      editor.value = text;
      editor.dispatchEvent(new Event("input", { bubbles: true }));
      editor.setSelectionRange(0, 0);
      editor.scrollTop = 0;
      editor.focus();
      message.textContent = "Imported " + file.name + ". " + notice;
    } catch (error) {
      if (ticket === revision)
        message.textContent =
          error instanceof ImportError
            ? error.message
            : "Unable to read this file. Check its format or export it as UTF-8 text.";
    } finally {
      busy = false;
      button.disabled = editor.readOnly;
      picker.value = "";
    }
  }
  picker.onchange = () => {
    if (picker.files) void load(picker.files);
  };
  const form = editor.form!;
  form.addEventListener("dragover", (event) => {
    if (event.dataTransfer?.types.includes("Files")) {
      event.preventDefault();
      form.classList.add("dragging");
    }
  });
  form.addEventListener("dragleave", () => form.classList.remove("dragging"));
  form.addEventListener("drop", (event) => {
    form.classList.remove("dragging");
    if (event.dataTransfer?.files.length) {
      event.preventDefault();
      void load(event.dataTransfer.files);
    }
  });
  return (pending: boolean) => {
    button.disabled = busy || pending;
    if (pending) invalidate();
  };
}
