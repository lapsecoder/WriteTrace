import { it, expect } from "vitest";
import { strToU8, zipSync } from "fflate";
import { readDocument, docxText } from "../src/lib/documents";
import { profile } from "../src/lib/dna";

const file = (name: string, text: string) =>
  ({
    name,
    size: text.length,
    arrayBuffer: async () => new TextEncoder().encode(text).buffer,
  }) as File;

it("preserves Unicode, Markdown syntax and normalized line endings", async () => {
  for (const name of ["test.TXT", "test.markdown", "test.md"])
    expect(
      (await readDocument(file(name, "# Words\r\n**Café** 😀"))).text,
    ).toBe("# Words\n**Café** 😀");
});
it("rejects unknown files, empty drafts, and oversized documents", async () => {
  await expect(readDocument(file("x.exe", "hi"))).rejects.toThrow(/Choose/);
  await expect(readDocument(file("x.txt", "   "))).rejects.toThrow(
    /no readable/,
  );
  await expect(readDocument(file("x.txt", "😀".repeat(30001)))).rejects.toThrow(
    /30,000/,
  );
  await expect(
    readDocument({ name: "x.pdf", size: 11 * 1024 * 1024 } as File),
  ).rejects.toThrow(/10 MB/);
});
it("extracts DOCX text across runs and ignores other ZIP entries", async () => {
  const bytes = zipSync({
    "word/document.xml": strToU8(
      '<w:document xmlns:w="urn:test"><w:body><w:p><w:r><w:t>Read</w:t></w:r><w:r><w:t>ing &amp; writing</w:t></w:r></w:p><w:p><w:t>Line</w:t><w:br/><w:t>Two</w:t></w:p></w:body></w:document>',
    ),
    "word/header1.xml": strToU8("private header"),
  });
  expect(await docxText(bytes)).toBe("Reading & writing\n\nLine\nTwo");
});
it("rejects malformed Word XML", async () => {
  await expect(
    docxText(zipSync({ "word/document.xml": strToU8("<broken>") })),
  ).rejects.toThrow();
});
it("computes sentence variation and paragraph lengths", () => {
  const dna = profile("Wait!\n\nHere are words.");
  expect(dna.mean).toBe(2);
  expect(dna.deviation).toBe(1);
  expect(dna.structure.map((p) => p.count)).toEqual([1, 3]);
  expect(profile("").mean).toBe(0);
});
it("retains highlight positions after emoji and normalizes case", () => {
  const text = "😀 Hello, hello! Hello.";
  const dna = profile(text);
  expect(
    dna.vocabulary[0]?.hits.map((h) => text.slice(h.start, h.end)),
  ).toEqual(["Hello", "hello", "Hello"]);
  expect(dna.unique).toBe(1);
  expect(dna.marks.map((m) => m.label)).toEqual([
    "Commas",
    "Exclamations",
    "Full stops",
  ]);
});
