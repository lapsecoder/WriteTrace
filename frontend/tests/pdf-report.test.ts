import { it, expect } from "vitest";
import { PDFDocument, PDFRawStream } from "pdf-lib";
import { unzlibSync, strFromU8 } from "fflate";
import { profile } from "../src/lib/dna";
import { createReport, reportStats } from "../src/lib/pdf-report";
import {
  okResponse,
  mixedResponse,
  abstainExtremeMachineResponse,
} from "./fixtures";

const stats = reportStats(profile("PrivateMarker. PrivateMarker again!"));
// The PDF writer emits hex-encoded WinAnsi strings in compressed page streams.
async function inspect(bytes: Uint8Array) {
  const doc = await PDFDocument.load(bytes);
  const text = doc.context
    .enumerateIndirectObjects()
    .flatMap(([, stream]) => {
      if (
        !(stream instanceof PDFRawStream) ||
        stream.dict.toString().includes("/ObjStm")
      )
        return [];
      const operators = strFromU8(unzlibSync(stream.contents));
      return Array.from(operators.matchAll(/<([0-9A-F]+)> Tj/g), (m) =>
        Buffer.from(m[1]!, "hex").toString("latin1"),
      );
    })
    .join(" ");
  return { text, pages: doc.getPageCount(), title: doc.getTitle() };
}

it("exports the model, evidence and rhythm without source words", async () => {
  expect(stats.bars).toEqual([1, 2]);
  expect(JSON.stringify(stats)).not.toContain("private");
  const doc = await inspect(await createReport(okResponse, stats));
  expect(doc.pages).toBe(2);
  expect(doc.title).toContain("WriteTrace");
  expect(doc.text).toContain(okResponse.model_version);
  expect(doc.text).toContain("Stylistic signals");
  expect(doc.text).toContain("84.7%");
  expect(doc.text).not.toContain("PrivateMarker");
});

it("withholds scores and evidence on abstention", async () => {
  const doc = await inspect(
    await createReport(abstainExtremeMachineResponse, stats),
  );
  expect(doc.pages).toBe(1);
  expect(doc.text).toContain("Insufficient evidence");
  expect(doc.text).not.toMatch(
    /probability is shown|Stylistic signals|Machine-generated|Human-written/,
  );
});

it("retains uncertainty and paginates unusually long warnings", async () => {
  const doc = await inspect(
    await createReport(
      { ...mixedResponse, warnings: ["Caution ".repeat(1500) + "ENDMARK"] },
      stats,
    ),
  );
  expect(doc.text).toContain("uncertain");
  expect(doc.text).toContain("ENDMARK");
  expect(doc.pages).toBeGreaterThan(2);
});

it("summarises every sentence in a long draft", () => {
  const result = reportStats(
    profile("Hello. ".repeat(71) + "Hello again now."),
  );
  expect(result.bars.length).toBe(36);
  expect(result.bars.at(-1)).toBe(2);
});
