import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { normalizeProviderInfo } from "../lib/models";
import { ModelControls } from "./ProvidersDialog";

const gemma = "gemma4_llamacpp";
const gpt = "gpt_oss_llamacpp";

function buttons(activeModel: string | null, pending: Parameters<typeof ModelControls>[0]["pending"] = null) {
  const provider = normalizeProviderInfo({
    id: "llamacpp", models: [gemma, gpt], can_start_local: true, active_model: activeModel,
  })!;
  const html = renderToStaticMarkup(createElement(ModelControls, { provider, pending, onAction: () => {} }));
  return Array.from(html.matchAll(/<button\b([^>]*)>([^<]+)<\/button>/g), ([, attrs, label]) => ({
    label, disabled: attrs!.includes("disabled="),
  }));
}

describe("managed profile controls", () => {
  it("offers both starts on a free port and only Stop for its current owner", () => {
    expect(buttons(null)).toEqual([
      { label: `Start ${gemma}`, disabled: false }, { label: `Start ${gpt}`, disabled: false },
    ]);
    expect(buttons(gemma)).toEqual([
      { label: `Stop ${gemma}`, disabled: false }, { label: `Start ${gpt}`, disabled: true },
    ]);
    expect(buttons(gpt)).toEqual([
      { label: `Start ${gemma}`, disabled: true }, { label: `Stop ${gpt}`, disabled: false },
    ]);
  });

  it("keeps the other start disabled during a stop", () => {
    expect(buttons(gemma, { kind: "stop", model: gemma })).toEqual([
      { label: "Stopping…", disabled: true }, { label: `Start ${gpt}`, disabled: true },
    ]);
  });
});
