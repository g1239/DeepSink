#!/usr/bin/env node
// With the site served locally, run node tools/check.mjs [--screenshots | --browser-screenshots].
// Install Playwright or set PLAYWRIGHT_MODULE to its index.mjs. Use --data-only for the binary check.
import assert from "node:assert/strict";
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

const data = new URL("../static/data/", import.meta.url);
const read = (file) => readFileSync(new URL(file, data));
const readIndex = (name) => JSON.parse(read(`${name}.json`));
const censusIndex = readIndex("census");
const census = read(censusIndex.binary);
const flipIndex = readIndex("flip-heads");
const flip = read(flipIndex.binary);
const args = process.argv.slice(2);
const tagline = "In next-scale image generators, attention sinks are not idle outlets. They are where the model reads back its own past.";
const subtitle = "Attention sinks in next-scale visual autoregression are anchored and aging: early sinks are fixed by the model's grid yet carry image content, and each frozen KV cache we follow, from 4×4 to 24×24, shifts scale by scale from synthesizing new content to referencing what the image already contains.";
const findingTwo = "Mirror the image and the 2×2 sinks stay put: a sink's original cell predicts its attention after the flip better than the mirror cell on 96/96 prompts; mirror the query's RoPE phase and they move (192/192). Yet they are not empty: 9.2% of the scale's slots carry 60% of its transferable content effect.";
const barCaption = "Sink mass (% of all attention) by source grid · Mean over 96 inputs per dataset.";
function displayPercent(value) {
  if (value === 0) return "0%";
  if (value * 100 < .1) return "<0.1%";
  return `${Math.round(value * 1000) / 10}%`;
}

assert.ok(census.length + read("census.json").length <= 8_000_000);
for (const [name, expected] of Object.entries({ "COCO-96": "65.44%", "Parti-96": "68.82%" })) {
  const { byte_offset } = censusIndex.fields[name].sink_mass;
  let early = 0;
  let total = 0;
  for (let head = 0; head < 512; head++) {
    for (let source = 0; source < 13; source++) {
      const value = census.readFloatLE(byte_offset + (head * 2 * 91 + 78 + source) * 4);
      if (source < 2) early += value;
      total += value;
    }
  }
  const share = `${(early / total * 100).toFixed(2)}%`;
  assert.equal(share, expected, name);
  console.log(`${name} step 12 conditional early sink mass share: ${share}`);
}

function readFlipField(name, site) {
  const { dtype, shape, byte_offset } = flipIndex.fields[name];
  const count = shape.slice(4).reduce((a, b) => a * b, 1);
  return Array.from({ length: count }, (_, i) => {
    const index = site * count + i;
    return dtype === "u1" ? flip.readUInt8(byte_offset + index) : flip.readFloatLE(byte_offset + index * 4);
  });
}

const figureHead = 27 * 16 + 4;
const figureSite = (figureHead * 13 + 4) * 2;
const figureCells = readFlipField("s1_cell_mass", figureSite).map(displayPercent);
assert.deepEqual([figureCells[1], figureCells[3], figureCells[5], figureCells[7]],
  ["11.9%", "10.7%", "11.7%", "10.5%"]);
assert.deepEqual(readFlipField("stays_counts", figureSite).slice(0, 2), [96, 96]);
console.log("L27/H4 step 4 right column: identity 11.9%, 10.7%; mirror 11.7%, 10.5%; 96/96 prompts");

function roundedCellLimit(field, firstStep) {
  const values = [];
  for (let site = 0; site < 512 * 13 * 2; site++) {
    if (Math.floor(site / 2) % 13 >= firstStep) values.push(...readFlipField(field, site));
  }
  values.sort((a, b) => a - b);
  const rank = .99 * (values.length - 1);
  const low = Math.floor(rank);
  const interpolated = values[low] + (rank - low) * (values[low + 1] - values[low]);
  return Math.round(interpolated * 1000) / 1000;
}
const cellLimits = { 2: roundedCellLimit("s1_cell_mass", 1), 4: roundedCellLimit("s2_cell_mass", 2) };

function expectedColor(value, limit) {
  if (Number.isNaN(value)) return "var(--grid)";
  if (value === 0) return "var(--grid)";
  const t = .12 + .88 * Math.min(value / limit, 1);
  return `rgb(${Math.round(246 - 52 * t)}, ${Math.round(217 - 193 * t)}, ${Math.round(224 - 133 * t)})`;
}

async function checkSelector(page, dataset, step, cfg, metric) {
  const styles = await page.locator(".head-cell").evaluateAll((cells) =>
    cells.map((cell) => [cell.title, cell.style.backgroundColor]));
  const base = censusIndex.fields[dataset].sink_mass.byte_offset;
  const limit = metric === "early" ? .4 : 1;
  for (const [id, [title, fill]] of styles.entries()) {
    const offset = base + 4 * ((id * 2 + cfg) * 91 + step * (step + 1) / 2);
    const value = metric === "early"
      ? census.readFloatLE(offset) + (step ? census.readFloatLE(offset + 4) : 0)
      : readFlipField("stays_score", (id * 13 + step) * 2 + cfg)[0];
    assert.equal(title.split(" · ")[1], Number.isNaN(value) ? "No value" : displayPercent(value));
    assert.equal(fill, expectedColor(value, limit));
  }
}

async function selectHead(page, layer, head) {
  for (const [id, value] of Object.entries({ layer, head })) {
    const input = page.locator(`#${id}`);
    await input.fill(String(value));
    await input.press("Tab");
  }
  assert.match(await page.locator("#selection-value").textContent(), new RegExp(`^Layer ${layer}, head ${head} ·`));
}

async function checkFlip(page, { headId, step, cfg }) {
  const layer = Math.floor(headId / 16), head = headId % 16;
  const site = (headId * 13 + step) * 2 + cfg;
  await page.locator("#summary").selectOption("stays");
  await selectHead(page, layer, head);
  await page.locator("#step").fill(String(step));
  await page.locator("#cfg").selectOption(String(cfg));
  const [eligible, same] = readFlipField("stays_counts", site);
  const [score] = readFlipField("stays_score", site);
  assert.equal(await page.locator("#flip-result").textContent(), eligible
    ? `Same cell closer in ${same} of ${eligible} prompts`
    : "No 2×2 sink at this step");
  assert.equal(await page.locator("#strongest-legend").isVisible(), eligible > 0);
  if (eligible > 0) {
    assert.equal(await page.locator("#strongest-legend").textContent(), "outline: cell with the highest mean attention");
  }
  assert.equal(await page.locator("#selection-value").textContent(),
    `Layer ${layer}, head ${head} · ${Number.isNaN(score) ? "No value" : displayPercent(score)}`);
  for (const [size, field] of [[2, "s1_cell_mass"], [4, "s2_cell_mass"]]) {
    const cells = page.locator(`#flip-maps .cell-map[data-size="${size}"] > *`);
    const actual = await cells.evaluateAll((nodes) => nodes.map((node) => ({
      text: node.textContent, label: node.title.split(" · ")[1], fill: node.style.backgroundColor,
    })));
    const values = readFlipField(field, site);
    assert.deepEqual(actual, values.map((value) => ({
      text: size === 2 ? displayPercent(value) : "", label: displayPercent(value),
      fill: expectedColor(value, cellLimits[size]),
    })));
    if (size === 2) {
      const identity = values.slice(0, 4);
      const mirror = values.slice(4, 8);
      const identityMax = identity.indexOf(Math.max(...identity));
      const mirrorMax = mirror.indexOf(Math.max(...mirror));
      const expectedMirror = identityMax === mirrorMax ? identityMax : mirrorMax;
      assert.deepEqual(await page.locator("#identity-maps .strongest-sink").evaluateAll((nodes) => nodes.map((node) =>
        [...node.parentElement.children].indexOf(node))), eligible ? [identityMax] : []);
      assert.deepEqual(await page.locator("#mirror-maps .strongest-sink").evaluateAll((nodes) => nodes.map((node) =>
        [...node.parentElement.children].indexOf(node))), eligible ? [expectedMirror] : []);
    }
  }
  await checkSelector(page, "Parti-96", step, cfg, "stays");
  console.log(`Flip L${layer} H${head}, step ${step}, CFG ${cfg}: ${same}/${eligible}, 40 cell values, colors and score match`);
}

async function revealPage(page) {
  for (const finding of await page.locator(".finding").all()) {
    for (const figure of await finding.locator("figure").all()) await figure.scrollIntoViewIfNeeded();
  }
  for (const video of await page.locator("video").all()) {
    await video.waitFor({ state: "visible" });
    await video.scrollIntoViewIfNeeded();
    await page.waitForFunction((node) => !node.paused && node.readyState >= 2, await video.elementHandle());
    assert.ok(await video.evaluate((node) => node.autoplay && node.muted && node.loop && node.playsInline));
  }
  await page.locator("#head-browser").scrollIntoViewIfNeeded();
  await page.locator("#explorer").waitFor({ state: "visible" });
  await page.locator("img:visible").evaluateAll((images) => Promise.all(images.map((image) => image.decode())));
}

async function checkEmptyBarChart(page, step) {
  const chart = page.locator("#bar-chart.bar-empty");
  const detail = page.locator("#bar-detail");
  assert.equal(await chart.isVisible(), true);
  assert.equal(await page.locator("#bar-caption").innerText(), barCaption);
  assert.deepEqual(await chart.locator(".bar-guide span").allTextContents(), ["10%", "5%", "0%"]);
  assert.equal(await chart.locator(".bar-mark").count(), 0);
  assert.equal(await detail.innerText(), `No sinks for this head at step\u00a0${step}. Try another step or head.`);
  const frame = await chart.locator(".bar-guides").boundingBox();
  const message = await detail.boundingBox();
  assert.ok(message.y >= frame.y && message.y + message.height <= frame.y + frame.height);
}

async function checkBrowserLayout(page, width, height, screenshot) {
  const mobile = width === 390;
  const measurements = [];
  const slider = page.locator("#step");
  const branch = page.locator("#cfg");
  const datasetButton = (dataset) => page.locator(`[data-dataset="${dataset}"]`);
  let baseline;
  await page.locator(".browser-link").click();
  await page.mouse.move(0, 0);
  for (const dataset of Object.keys(censusIndex.fields)) {
    await datasetButton(dataset).click();
    for (const cfg of ["0", "1"]) {
      await branch.selectOption(cfg);
      for (let step = 0; step <= 12; step++) {
        await slider.fill(String(step));
        const layout = await page.evaluate(() => {
          const box = (selector) => document.querySelector(selector).getBoundingClientRect().toJSON();
          const texts = [...document.querySelectorAll("#head-browser *")].filter((node) =>
            node.getClientRects().length && (node.matches("select, input[type=number]") ||
              [...node.childNodes].some((child) => child.nodeType === Node.TEXT_NODE && child.textContent.trim())));
          return {
            explorer: box("#explorer"), left: box(".selector-panel"), right: box(".browser-views"),
            toolbar: box(".shared-controls"), heading: box("#browser-title"),
            cellWidth: Math.min(...[...document.querySelectorAll(".head-cell")].map((cell) => cell.getBoundingClientRect().width)),
            fontSize: Math.min(...texts.map((node) => parseFloat(getComputedStyle(node).fontSize))),
            mapCount: document.querySelectorAll(".cell-map").length,
            placeholders: [...document.querySelectorAll(".cell-map-placeholder")].map((node) => node.textContent),
            scrollWidth: document.documentElement.scrollWidth,
          };
        });
        const { explorer, left, right, toolbar, heading, cellWidth, fontSize, mapCount, placeholders, scrollWidth } = layout;
        const label = `${width}×${height} ${dataset} CFG ${cfg} step ${step}`;
        baseline ??= [explorer.height, left.height, right.height];
        for (const [i, box] of [explorer, left, right].entries()) {
          assert.ok(Math.abs(box.height - baseline[i]) < .1, `${label} height changed: ${box.height} vs ${baseline[i]}`);
        }
        assert.equal(scrollWidth, width, `${label} horizontal overflow`);
        assert.ok(cellWidth >= 14 && fontSize >= 11.5, `${label} head cells ${cellWidth}px, text ${fontSize}px`);
        assert.ok(toolbar.bottom <= Math.min(left.top, right.top), `${label} toolbar position`);
        assert.equal(mapCount, 2 * Math.min(step, 2), label);
        const missingMaps = step === 0 ? ["2×2 from step 1", "4×4 from step 2"] : step === 1 ? ["4×4 from step 2"] : [];
        assert.deepEqual(placeholders, [...missingMaps, ...missingMaps], label);
        if (mobile) {
          assert.ok(right.top >= left.bottom, `${label} mobile stack`);
        } else {
          assert.ok(Math.abs(left.bottom - right.bottom) <= 40, `${label} column bottoms`);
          assert.ok(explorer.height <= height && explorer.top >= 0 && explorer.bottom <= height, `${label} explorer viewport fit`);
          if (width === 1440) assert.ok(heading.top >= 0, `${label} heading in view`);
        }
        measurements.push({ dataset, cfg, step, left, right, explorer, cellWidth, fontSize });
      }
    }
  }
  await datasetButton("COCO-96").click();
  await branch.selectOption("0");
  if (screenshot) {
    await page.mouse.move(0, 0);
    for (const step of width === 1440 ? [1, 6, 12] : [6]) {
      await slider.fill(String(step));
      const path = screenshot(`browser-${width}-step${step}`);
      if (mobile) await page.locator("#head-browser").screenshot({ path, animations: "disabled" });
      else await page.screenshot({ path, animations: "disabled" });
    }
  }
  await slider.fill("4");
  console.log(`${width}×${height}: all 52 layouts passed; explorer / selector / views heights ${baseline.map((n) => n.toFixed(1)).join(" / ")} px`);
  return { width, height, measurements };
}

async function checkPage() {
  const modulePath = process.env.PLAYWRIGHT_MODULE;
  const { chromium } = await import(modulePath ? pathToFileURL(modulePath).href : "playwright");
  const launchOptions = process.env.CHROME_SINGLE_PROCESS
    ? { args: ["--single-process", "--disable-gpu", "--in-process-gpu"] }
    : { channel: "chrome", args: ["--disable-crash-reporter"] };
  const url = new URL(process.env.SITE_URL || "http://127.0.0.1:8765/");
  const screenshot = (name) => fileURLToPath(new URL(`../preview/${name}.png`, import.meta.url));
  const capture = args.includes("--screenshots");
  const captureBrowser = capture || args.includes("--browser-screenshots");
  const layouts = [];
  if (captureBrowser) mkdirSync(new URL("../preview/", import.meta.url), { recursive: true });
  for (const [width, height] of [[1440, 900], [1280, 800], [390, 844]]) {
    const browser = await chromium.launch(launchOptions);
    try {
      const mobile = width === 390;
      const context = await browser.newContext({
        viewport: { width, height },
        isMobile: mobile, hasTouch: mobile,
        permissions: ["clipboard-read", "clipboard-write"],
      });
      const page = await context.newPage();
      const errors = [];
      const assets = new Map();
      const requests = [];
      page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
      page.on("pageerror", (error) => errors.push(error.message));
      page.on("request", (request) => {
        const resource = new URL(request.url());
        if (resource.protocol.startsWith("http")) {
          requests.push(resource.pathname);
          if (resource.origin !== url.origin) errors.push(`External request: ${resource.href}`);
        }
      });
      page.on("response", (response) => {
        if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
        const bytes = Number(response.headers()["content-length"] ?? 0);
        assets.set(response.url(), bytes);
      });
      await page.goto(url.href, { waitUntil: "networkidle" });
      assert.equal(await page.locator('[data-link="video"]').isVisible(), false);
      assert.ok(!requests.some((path) => path.includes("/static/data/")));
      assert.equal(await page.locator(".publication-subtitle").textContent(), tagline);
      for (const selector of ['meta[name="description"]', 'meta[property="og:description"]', 'meta[name="twitter:description"]']) {
        assert.equal(await page.locator(selector).getAttribute("content"), subtitle);
      }
      assert.equal(await page.locator(".finding-flip .finding-details p").first().textContent(), findingTwo);
      assert.equal(await page.locator(".finding-details").count(), 3);
      assert.equal(await page.locator(".models-table tbody tr").count(), 5);
      assert.match(await page.locator(".models-table").textContent(), /autoregressive–diffusion hybrid/);
      assert.match(await page.locator(".table-notes").textContent(), /Among visual sinks/);
      assert.equal(await page.locator(".lens-card").count(), 3);
      assert.ok((await page.locator(".abstract-section p").textContent()).includes("beyond which the sinks no longer lead in carrying the reference"));
      assert.ok(!(await page.locator(".abstract-section p").textContent()).includes("beyond which the sinks stop carrying the reference"));
      assert.ok((await page.locator(".paper-figure figcaption").textContent()).includes("(C) As the frozen cache ages, its sinks build a coarse reference to existing image content."));
      assert.equal(await page.locator("#bar-caption").textContent(), barCaption);
      assert.equal(await page.locator(".flip-panel .panel-heading-row + .flip-provenance").textContent(), "From a separate all-head capture: 96 Parti prompts, each image and its left–right mirror re-encoded.");
      assert.equal(await page.locator(".flip-unit").textContent(), "Attention per cell (% of all attention)");
      assert.equal(await page.locator(".browser-notes p").nth(0).textContent(), "Paper’s frozen-head result: the same cell is closer on 96/96 prompts.");
      assert.equal(await page.locator(".browser-notes p").nth(1).textContent(), "The Parti census uses generated histories; per-head values are descriptive.");
      const landingBytes = [...assets.values()].reduce((a, b) => a + b, 0);
      await page.locator(".browser-link").click();
      await page.mouse.move(0, 0);
      await page.locator("#explorer").waitFor({ state: "visible" });
      if (!mobile) {
        const initial = await page.locator("#explorer").boundingBox();
        assert.ok(initial.y >= 0 && initial.y + initial.height <= height, `${width}×${height} explorer after first click`);
      }
      await revealPage(page);
      assert.equal(await page.locator("#cell-detail").textContent(), "Hover or tap a 4×4 cell to see its attention.");
      assert.equal(await page.locator(".head-cell").count(), 512);
      assert.equal(await page.locator(".heat-cell").count(), 91);
      assert.equal(await page.locator("#step").inputValue(), "4");
      assert.equal(await page.locator(".heat-row[aria-pressed=true]").getAttribute("aria-label"), "Select read step 4");
      assert.equal(await page.locator("#selection-value").textContent(), "Layer 27, head 4 · 19.1%");
      assert.deepEqual(await page.locator('[data-size="2"] span').allTextContents(), figureCells);
      assert.equal(await page.locator("#flip-result").textContent(), "Same cell closer in 96 of 96 prompts");
      assert.equal(await page.locator("#identity-maps [data-size='2'] .strongest-sink").count(), 1);
      assert.equal(await page.locator("#mirror-maps [data-size='2'] .strongest-sink").count(), 1);
      assert.equal(await page.locator("#strongest-legend").textContent(), "outline: cell with the highest mean attention");
      assert.equal(await page.locator("#identity-maps [data-size='2'] .strongest-sink").evaluate((node) => getComputedStyle(node).outlineWidth), "2px");
      await checkSelector(page, "COCO-96", 4, 0, "early");
      const heatCells = await page.locator(".heat-row").first().locator(".heat-cell").evaluateAll((nodes) => nodes.map((node) => node.getAttribute("fill")));
      assert.deepEqual(heatCells, ["var(--grid)"]);
      const zeroHead = Array.from({ length: 512 }, (_, id) => id).find((id) => {
        const offset = censusIndex.fields["COCO-96"].sink_mass.byte_offset + 4 * (id * 2 * 91 + 10);
        return census.readFloatLE(offset) + census.readFloatLE(offset + 4) === 0;
      });
      assert.equal(await page.locator(".head-cell").nth(zeroHead).evaluate((cell) => cell.style.backgroundColor), "var(--grid)");
      const allFindingText = await page.locator(".finding-text").evaluateAll((nodes) => nodes.map((node) => {
        const { x, width } = node.getBoundingClientRect();
        return [x, width];
      }));
      assert.ok(allFindingText.every(([x, width]) => x === allFindingText[0][0] && width === allFindingText[0][1]));
      assert.match(await page.locator(".finding-count img").getAttribute("src"), /finding1-countmass\.webp$/);
      const takeaway = (await page.locator(".takeaway-section li").allTextContents()).join(" ");
      assert.match(takeaway, /gpt-oss-style/);
      assert.match(takeaway, /In next-scale models the sinks carry content/);
      assert.match(takeaway, /zeroing their values did not become cheaper/);
      assert.ok((await page.locator(".takeaway-section li").evaluateAll((items) =>
        items.every((item) => getComputedStyle(item).borderLeftColor === "rgb(165, 174, 192)"))));
      assert.ok((await page.locator("video").evaluateAll((videos) => videos.every((video) =>
        video.currentSrc.endsWith("-web.mp4") && video.poster.endsWith("-web-poster.png")))));
      const selectorZero = await page.locator(".selector-legend .zero-key i").evaluate((node) => getComputedStyle(node).backgroundColor);
      const heatZero = await page.locator(".heatmap-legend .zero-key i").evaluate((node) => getComputedStyle(node).backgroundColor);
      assert.equal(selectorZero, "rgb(230, 233, 241)");
      assert.equal(heatZero, selectorZero);
      const plottedBars = await page.locator(".bar-columns").boundingBox();
      const plottedHeat = await page.locator(".heat-row").last().boundingBox();
      if (mobile) {
        assert.ok(plottedHeat.width >= plottedBars.width && Math.abs(plottedHeat.x - plottedBars.x) < 1);
      } else {
        assert.ok(plottedHeat.x >= plottedBars.x + plottedBars.width);
      }
      const sides = censusIndex.source_sizes.map((size) => String(Math.sqrt(size)));
      for (const axis of [".bar-columns", ".heat-sizes"]) {
        const labels = page.locator(`${axis} .bar-grid-size`);
        assert.deepEqual(await labels.allTextContents(), sides);
        assert.ok(await labels.evaluateAll((nodes) => nodes.every((node, i) => {
          const { writingMode, transform, fontSize } = getComputedStyle(node);
          return writingMode === "horizontal-tb" && transform === "none" && parseFloat(fontSize) >= 10.5 &&
            (!i || nodes[i - 1].getBoundingClientRect().right <= node.getBoundingClientRect().left);
        })));
      }
      assert.deepEqual(await page.locator(".bar-x-title, .heat-x-title").allTextContents(),
        Array(2).fill("Source grid (side × side)"));
      const scaleFive = page.locator(".bar-column").nth(5);
      assert.match(await scaleFive.getAttribute("aria-label"), /^12×12 \(s5\)/);
      assert.equal(await scaleFive.getAttribute("title"), await scaleFive.getAttribute("aria-label"));
      assert.match(await page.locator(".heat-row").nth(5).locator("title").last().textContent(), /12×12 \(s5\)/);
      await page.locator("#step").fill("1");
      assert.equal(await page.locator("#selection-value").textContent(), "Layer 27, head 4 · 0%");
      await checkEmptyBarChart(page, 1);
      await page.locator("#step").fill("4");
      layouts.push(await checkBrowserLayout(page, width, height, captureBrowser ? screenshot : null));
      await page.evaluate(() => window.scrollTo(0, 0));

      if (capture && width !== 1280) await page.screenshot({ path: screenshot(`page-${width}`), fullPage: true, animations: "disabled" });
      if (!mobile) {
        if (capture && width === 1440) await page.locator("#head-browser").screenshot({ path: screenshot("browser-layer27-head4") });
        await page.locator(".heat-row").nth(7).click();
        assert.equal(await page.locator("#step").inputValue(), "7");
        assert.equal(await page.locator("#flip-result").textContent(), "Same cell closer in 96 of 96 prompts");
        await page.locator("#step").fill("12");
        await checkSelector(page, "COCO-96", 12, 0, "early");
        assert.equal(await page.locator("#selection-value").textContent(), "Layer 27, head 4 · 0%");
        await checkEmptyBarChart(page, 12);
        assert.equal(await page.locator("#heatmap").isVisible(), true);
        assert.deepEqual(await page.locator('[data-size="2"] span').allTextContents(), Array(8).fill("<0.1%"));
        assert.equal(await page.locator('[data-size="2"] span').first().evaluate((node) => node.style.backgroundColor),
          expectedColor(readFlipField("s1_cell_mass", (figureHead * 13 + 12) * 2)[0], cellLimits[2]));
        await page.locator("#step").fill("4");
        await selectHead(page, 0, 0);
        if (capture && width === 1440) await page.locator("#head-browser").screenshot({ path: screenshot("browser-layer0-head0") });
        await page.locator(".head-cell[aria-selected=true]").press("ArrowRight");
        assert.equal(await page.locator("#head").inputValue(), "1");
        await page.locator('button[data-dataset="Parti-96"]').click();
        assert.match(await page.locator("#summary-note").textContent(), /Parti-96/);
        await page.locator("#step").fill("0");
        await checkSelector(page, "Parti-96", 0, 0, "early");
        await checkEmptyBarChart(page, 0);
        assert.equal(await page.locator("#flip-maps .cell-map").count(), 0);
        assert.equal(await page.locator("#flip-result").textContent(), "No 2×2 sink at this step");
        await page.locator("#summary").selectOption("stays");
        await checkFlip(page, { headId: 4 * 16 + 13, step: 8, cfg: 0 });
        assert.equal(await page.locator("#identity-maps [data-size='2'] .strongest-sink").evaluate((node) =>
          [...node.parentElement.children].indexOf(node)), 3);
        assert.equal(await page.locator("#mirror-maps [data-size='2'] .strongest-sink").evaluate((node) =>
          [...node.parentElement.children].indexOf(node)), 1);

        // Fixed seed makes the random draws reproducible across runs.
        let seed = 20261126;
        function random(limit) {
          seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
          return Math.floor(seed / 2 ** 32 * limit);
        }
        const seen = new Set();
        for (const [step, cfg, hasSink] of [[12, 0, true], [2 + random(10), 1, true], [12, 0, false]]) {
          const choices = Array.from({ length: 512 }, (_, id) => id).filter((id) =>
            !seen.has(id) && Boolean(readFlipField("stays_counts", (id * 13 + step) * 2 + cfg)[0]) === hasSink);
          const headId = choices[random(choices.length)];
          seen.add(headId);
          await checkFlip(page, { headId, step, cfg });
        }
        for (const [preset, layer, head, step, value] of [["early-strong", 29, 7, 12, "63.4%"], ["many-weak", 2, 12, 12, "0%"], ["anchored", 27, 4, 4, "19.1%"]]) {
          await page.locator(`.preset-button[data-preset="${preset}"]`).click();
          assert.equal(await page.locator("#step").inputValue(), String(step));
          assert.equal(await page.locator("#selection-value").textContent(), `Layer ${layer}, head ${head} · ${value}`);
        }
        await page.locator("#copy-bibtex").click();
        assert.equal(await page.evaluate(() => navigator.clipboard.readText()), await page.locator("#citation").textContent());
      } else {
        const smallCell = page.locator('#mirror-maps [data-size="4"] button').nth(6);
        await smallCell.tap();
        assert.equal(await page.locator("#cell-detail").innerText(), await smallCell.getAttribute("aria-label"));
        await page.locator(".heat-row").nth(2).tap();
        assert.equal(await page.locator("#step").inputValue(), "2");
        await page.locator(".head-cell").first().tap();
        assert.equal(await page.locator("#layer").inputValue(), "0");
        assert.equal(await page.locator("#head").inputValue(), "0");
        const selector = await page.locator(".selector-panel").boundingBox();
        const views = await page.locator(".browser-views").boundingBox();
        assert.ok(views.y >= selector.y + selector.height);
      }
      assert.deepEqual(errors, [], `${width}px browser errors`);
      const totalBytes = [...assets.values()].reduce((a, b) => a + b, 0);
      console.log(`${width}px: no browser errors or horizontal overflow; landing ${landingBytes} bytes; ${totalBytes} bytes across ${assets.size} resources after interaction`);
      await context.close();
    } finally {
      await browser.close();
    }
  }
  if (captureBrowser) {
    writeFileSync(new URL("../preview/browser-layout.json", import.meta.url), JSON.stringify(layouts, null, 2) + "\n");
  }
}

if (!args.includes("--data-only")) await checkPage();
