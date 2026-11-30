import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { ArchitectureMap } from "./ArchitectureMap";

it("renders the Sage decoder and MTP counts separately", () => {
  const html = renderToStaticMarkup(createElement(ArchitectureMap, { samples: [], architecture: {
    model: "sage", arch: "qwen35moe", block_count: 41, nextn_predict_layers: 1, full_attention_interval: 4,
  } }));
  expect(html).toContain("<dt>Слоёв декодера</dt><dd>40</dd>");
  expect(html).toContain("<dt>Блоков MTP</dt><dd>1</dd>");
  expect(html).toContain("<dt>Интервал полного внимания</dt><dd>4</dd>");
});

it("renders Inkling's physical blocks and repeated applications separately", () => {
  const html = renderToStaticMarkup(createElement(ArchitectureMap, { samples: [], architecture: {
    model: "inkling", block_count: 24, decoder_block_count: 24,
    loop: { core_start: 6, core_end: 18, num_passes: 3 },
  } }));
  expect(html).toContain("<dt>Физических блоков</dt><dd>24</dd>");
  expect(html).toContain("<dt>Проходы через слои 6–17</dt><dd>3</dd>");
  expect(html).toContain("<dt>Применений слоёв на токен</dt><dd>48</dd>");
  expect(html).not.toContain("Блоков MTP");
});
