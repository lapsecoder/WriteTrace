import { expect, it } from "vitest";
import { metrics, summary } from "../src/lib/desk";
import { abstainResponse } from "./fixtures";

it("counts vocabulary without case or punctuation duplicates", () => {
  expect(metrics("Hello, hello! Another word.")).toMatchObject({
    sentences: 2, unique: 3, time: "1 min"
  });
  expect(metrics("")).toEqual({ sentences: 0, unique: 0, time: "—", ease: "—" });
  expect(metrics("one ".repeat(201)).time).toBe("2 min");
});

it("keeps raw scores out of abstained history entries", () => {
  expect(summary(abstainResponse)).toBe(abstainResponse.word_count + " words · Insufficient evidence");
});
