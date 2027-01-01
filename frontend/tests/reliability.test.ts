import { expect, it } from "vitest";
import { reliability } from "../src/lib/reliability";
import { renderResultHtml } from "../src/lib/render-result";
import {
  okResponse,
  mixedResponse,
  abstainExtremeMachineResponse,
} from "./fixtures";
import evidence from "../src/lib/benchmark-counts.json";

it("keeps each label count within its actual class denominator", () => {
  for (const set of Object.values(evidence.sets)) {
    for (const i of [0, 1]) {
      const total = Object.entries(set)
        .filter(([key]) => key !== "total")
        .reduce((sum, [, v]) => sum + v[i]!, 0);
      expect(total).toBe(set.total[i]);
    }
  }
  const view = reliability(okResponse)!;
  expect(view.rows).toHaveLength(6);
  expect(view.rows[0]?.machine).toMatchObject({
    count: 756,
    total: 30431,
    percent: "2.5%",
  });
  expect(view.summary).toContain("AI-generated");
});
it("shows the matching human label rate rather than the binary rate", () => {
  const view = reliability({
    ...okResponse,
    label: "likely_machine",
    decision: "machine",
    machine_probability: 0.9,
    human_probability: 0.1,
  })!;
  expect(view.rows[0]?.human).toMatchObject({
    count: 695,
    total: 16712,
    percent: "4.2%",
  });
  expect(view.summary).toContain("human-written");
});
it("hides benchmark data if the model or policy changes", () => {
  for (const change of [
    { model_version: "next" },
    { calibrator: "new" },
    { model_name: "new" },
    { threshold: 0.55 },
    { gate: { ...okResponse.gate, min_words: 100 } },
    { gate: { ...okResponse.gate, mixed_band: null } },
  ]) {
    expect(reliability({ ...okResponse, ...change })?.rows).toEqual([]);
  }
});
it("shows no rates for abstentions and no categorical decision for mixed text", () => {
  expect(reliability(abstainExtremeMachineResponse)).toBeNull();
  const html = renderResultHtml(mixedResponse);
  expect(html).toContain("Undecided");
  expect(html).not.toContain("Model decision:");
});
it("surfaces caution and escapes untrusted warnings", () => {
  const html = renderResultHtml({ ...okResponse, warnings: ["<img src=x>"] });
  expect(html).toContain("Extra caution");
  expect(html).not.toContain("<img");
});
