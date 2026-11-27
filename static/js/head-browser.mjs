const $ = (id) => document.getElementById(id);
const state = { layer: 27, head: 4, step: 4, dataset: "COCO-96", cfg: 0, summary: "early" };
const layers = 32;
const heads = 16;
const steps = 13;
const earlyMassLimit = 0.4;
const sourceAxisTitle = "Source grid (side × side)";
// Visible-cell 99th percentiles in the flip bundle, pooled over heads, reads, CFG and views.
// Round each endpoint to the displayed 0.1 percentage point.
const cellMassLimits = { 2: 0.308, 4: 0.068 };
const packed = steps * (steps + 1) / 2;
function percent(fraction) {
  if (fraction === 0) return "0%";
  if (fraction < .001) return "<0.1%";
  return `${Number((fraction * 100).toFixed(1))}%`;
}
const triangular = (step) => step * (step + 1) / 2;

let census;
let flip;
let sourceSides;
let cells;
let selectedCell;
let summaryKey;
let summaryValues;

function color(value) {
  if (!Number.isFinite(value) || value === 0) return "var(--grid)";
  const fraction = 0.12 + 0.88 * Math.max(0, Math.min(1, value));
  const colors = [[246, 217, 224], [194, 24, 91]];
  const rgb = colors[0].map((start, i) => Math.round(start + (colors[1][i] - start) * fraction));
  return `rgb(${rgb.join(",")})`;
}

async function loadData(name) {
  const url = new URL(`../data/${name}.json`, import.meta.url);
  const metadataResponse = await fetch(url);
  if (!metadataResponse.ok) throw new Error(`Could not load ${name} metadata`);
  const index = await metadataResponse.json();
  const binaryResponse = await fetch(new URL(index.binary, url));
  if (!binaryResponse.ok) throw new Error(`Could not load ${name} data`);
  return { index, binary: await binaryResponse.arrayBuffer() };
}

function field(binary, { dtype = "<f4", byte_offset, byte_length }) {
  return dtype === "u1"
    ? new Uint8Array(binary, byte_offset, byte_length)
    : new Float32Array(binary, byte_offset, byte_length / 4);
}

function censusOffset(headId, cfg, step) {
  return (headId * 2 + cfg) * packed + triangular(step);
}

function flipSite(headId, step, cfg) {
  return (headId * steps + step) * 2 + cfg;
}

function sourceLabel(source) {
  const side = sourceSides[source];
  return `${side}×${side}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function gridLabel(text, role) {
  const label = el("span", "grid-axis", text);
  label.setAttribute("role", role);
  return label;
}

function buildHeadGrid() {
  const grid = $("head-grid");
  const header = el("div", "head-grid-row");
  header.setAttribute("role", "row");
  grid.setAttribute("aria-rowcount", layers + 1);
  grid.setAttribute("aria-colcount", heads + 1);
  header.append(gridLabel("L", "columnheader"));
  for (let head = 0; head < heads; head++) header.append(gridLabel(head, "columnheader"));
  grid.append(header);

  cells = Array.from({ length: layers }, (_, layer) => {
    const row = el("div", "head-grid-row");
    row.setAttribute("role", "row");
    row.append(gridLabel(layer, "rowheader"));
    const layerCells = Array.from({ length: heads }, (_, head) => {
      const cell = el("button", "head-cell");
      cell.type = "button";
      cell.tabIndex = -1;
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-selected", "false");
      cell.addEventListener("click", () => setHead(layer, head));
      row.append(cell);
      return cell;
    });
    grid.append(row);
    return layerCells;
  }).flat();

  const arrows = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
  grid.addEventListener("keydown", (event) => {
    const move = arrows[event.key];
    if (!move || !event.target.matches(".head-cell")) return;
    event.preventDefault();
    setHead(state.layer + move[0], state.head + move[1]);
    selectedCell.focus();
  });

  for (const swatches of document.querySelectorAll(".legend-swatches")) {
    for (let i = 1; i <= 5; i++) {
      const swatch = el("i");
      swatch.style.backgroundColor = color(i / 5);
      swatches.append(swatch);
    }
  }
}

function setHead(layer, head) {
  state.layer = Math.max(0, Math.min(layer, layers - 1));
  state.head = Math.max(0, Math.min(head, heads - 1));
  render();
}

function renderSelector(headId) {
  const key = [state.summary, state.dataset, state.step, state.cfg].join("/");
  if (key !== summaryKey) {
    summaryKey = key;
    const mass = census[state.dataset].sink_mass;
    summaryValues = cells.map((cell, id) => {
      let value;
      if (state.summary === "early") {
        const offset = censusOffset(id, state.cfg, state.step);
        value = mass[offset] + (state.step >= 1 ? mass[offset + 1] : 0);
      } else {
        value = flip.stays_score[flipSite(id, state.step, state.cfg)];
      }
      const detail = Number.isFinite(value) ? percent(value) : "No value";
      const label = `Layer ${Math.floor(id / heads)}, head ${id % heads} · ${detail}`;
      cell.style.backgroundColor = color(state.summary === "early" ? value / earlyMassLimit : value);
      cell.setAttribute("aria-label", label);
      cell.title = label;
      return value;
    });
    $("summary-max").textContent = state.summary === "early" ? `${percent(earlyMassLimit)}+` : "100%";
    document.querySelector(".legend-unavailable").hidden = state.summary !== "stays";
    $("summary-note").textContent = state.summary === "early"
      ? `Sink mass on 1×1 and 2×2 as a percentage of all attention · ${state.dataset}, step ${state.step}.`
      : `Share of eligible prompts closer in the same cell · Parti-96, step ${state.step}.`;
  }

  if (selectedCell) {
    selectedCell.tabIndex = -1;
    selectedCell.setAttribute("aria-selected", "false");
  }
  selectedCell = cells[headId];
  selectedCell.tabIndex = 0;
  selectedCell.setAttribute("aria-selected", "true");
  $("layer").value = state.layer;
  $("head").value = state.head;
  const value = summaryValues[headId];
  $("selection-value").textContent = `Layer ${state.layer}, head ${state.head} · ${Number.isFinite(value) ? percent(value) : "No value"}`;
}

function topTick(max) {
  return [0.002, 0.004, 0.01, 0.02, 0.04, 0.1, 0.2, 0.4, 1]
    .find((limit) => limit >= max) ?? 1;
}

function renderBars(mass, count) {
  const chart = $("bar-chart");
  const barDetail = $("bar-detail");
  const max = Math.max(...mass);
  const empty = max === 0;
  chart.classList.toggle("bar-empty", empty);
  if (empty) barDetail.textContent = `No sinks for this head at step\u00a0${state.step}. Try another step or head.`;
  const peak = empty ? .1 : topTick(max);
  const guides = el("div", "bar-guides");
  guides.setAttribute("aria-hidden", "true");
  for (const fraction of [peak, peak / 2, 0]) {
    const guide = el("span", "bar-guide");
    guide.append(el("span", "", percent(fraction)));
    guides.append(guide);
  }
  const columns = el("div", "bar-columns");
  for (let source = 0; source < steps; source++) {
    const grid = sourceLabel(source);
    const button = el("button", "bar-column");
    button.type = "button";
    const track = el("span", "bar-track");
    const mark = el("span", "bar-mark");
    const axis = el("span", "bar-grid-size", sourceSides[source]);
    const detail = source <= state.step
      ? `${grid} (s${source}) · ${percent(mass[source])} mass · ${Number(count[source].toFixed(2))} mean sinks`
      : `${grid} (s${source}) · Not visible at step ${state.step}`;
    button.disabled = empty || source > state.step;
    button.title = detail;
    button.setAttribute("aria-label", detail);
    if (!button.disabled) {
      mark.style.height = `${100 * mass[source] / peak}%`;
      track.append(mark);
      const show = () => {
        columns.querySelector(".is-current")?.classList.remove("is-current");
        button.classList.add("is-current");
        barDetail.textContent = detail;
      };
      for (const event of ["pointerenter", "focus", "click"]) button.addEventListener(event, show);
      if (source === mass.indexOf(max)) show();
    }
    button.append(track, axis);
    columns.append(button);
  }
  chart.replaceChildren(guides, columns, el("p", "bar-x-title", sourceAxisTitle));
}

function svgElement(tag, attributes = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

function renderHeatmap(mass) {
  const peak = Math.max(...mass);
  $("heat-max").textContent = percent(peak);
  const rows = el("div", "heat-rows");
  rows.append(el("span", "heat-y-title", "Read step"));
  for (let step = 0; step < steps; step++) {
    const row = el("button", "heat-row");
    row.type = "button";
    row.setAttribute("aria-label", `Select read step ${step}`);
    row.setAttribute("aria-pressed", step === state.step);
    row.append(el("span", "heat-step", step));
    const strip = svgElement("svg", { viewBox: `0 0 ${steps * 100} 20`, preserveAspectRatio: "none", "aria-hidden": "true" });
    for (let source = 0; source <= step; source++) {
      const value = mass[triangular(step) + source];
      const tile = svgElement("rect", { class: "heat-cell", x: source * 100, width: 100, height: 20,
        rx: 3, fill: color(peak ? value / peak : 0) });
      const tooltip = svgElement("title");
      tooltip.textContent = `Step ${step}, ${sourceLabel(source)} (s${source}) · ${percent(value)}`;
      tile.append(tooltip);
      strip.append(tile);
    }
    row.append(strip);
    row.addEventListener("click", () => {
      $("step").value = step;
      state.step = step;
      render();
      // Rendering replaces the buttons. Keep keyboard focus on the selected row.
      $("heatmap").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
    });
    rows.append(row);
  }
  const labels = el("div", "heat-sizes");
  for (const side of sourceSides) labels.append(el("span", "bar-grid-size", side));
  $("heatmap").replaceChildren(rows, labels, el("p", "heat-x-title", sourceAxisTitle));
}

function renderFlip(headId) {
  const site = flipSite(headId, state.step, state.cfg);
  const [eligible, same] = flip.stays_counts.subarray(site * 4, site * 4 + 2);
  const fields = [[2, 1, flip.s1_cell_mass], [4, 2, flip.s2_cell_mass]];
  const views = [$("identity-maps"), $("mirror-maps")];
  $("strongest-legend").hidden = eligible === 0;
  const flipScale = $("flip-scale");
  flipScale.hidden = state.step < 1;
  flipScale.textContent = `Darkest shade (99th percentiles) · 2×2 ${percent(cellMassLimits[2])}, 4×4 ${percent(cellMassLimits[4])}.`;
  const detail = $("cell-detail");
  detail.hidden = state.step < 2;
  detail.textContent = "Hover or tap a 4×4 cell to see its attention.";

  for (const [view, target] of views.entries()) {
    target.replaceChildren();
    for (const [side, source, values] of fields) {
      const size = `${side}×${side}`;
      const slot = el("div", "cell-map-slot");
      slot.append(el("span", "cell-map-label", size));
      target.append(slot);
      if (source > state.step) {
        slot.append(el("p", "cell-map-placeholder", `${size} from step ${source}`));
        continue;
      }
      const map = el("div", "cell-map");
      map.dataset.size = side;
      map.style.setProperty("--side", side);
      map.setAttribute("role", "group");
      map.setAttribute("aria-label", `${size} grid`);
      const area = side * side;
      const offset = (site * 2 + view) * area;
      const cellsForView = values.subarray(offset, offset + area);
      const identity = values.subarray(site * 2 * area, site * 2 * area + area);
      const mirror = values.subarray((site * 2 + 1) * area, (site * 2 + 2) * area);
      const identityStrongest = side === 2 && eligible > 0 ? identity.indexOf(Math.max(...identity)) : -1;
      const mirrorStrongest = side === 2 && eligible > 0 ? mirror.indexOf(Math.max(...mirror)) : -1;
      const outlined = side === 2 ? (view === 0 ? identityStrongest :
        (identityStrongest === mirrorStrongest ? identityStrongest : mirrorStrongest)) : -1;
      for (const [index, value] of cellsForView.entries()) {
        const cell = side === 4 ? el("button") : el("span", "", percent(value));
        const fraction = value / cellMassLimits[side];
        cell.style.backgroundColor = color(fraction);
        cell.style.color = fraction > .68 ? "white" : "var(--ink)";
        cell.classList.toggle("strongest-sink", index === outlined);
        cell.title = `Row ${Math.floor(index / side) + 1}, column ${index % side + 1} · ${percent(value)}`;
        if (side === 4) {
          cell.type = "button";
          const label = `${view === 0 ? "Identity" : "Left–right mirror"} 4×4 · ${cell.title}`;
          cell.setAttribute("aria-label", label);
          const show = () => { detail.textContent = label; };
          for (const event of ["pointerenter", "focus", "click"]) cell.addEventListener(event, show);
        }
        map.append(cell);
      }
      slot.append(map);
    }
  }

  $("flip-result").textContent = eligible
    ? `Same cell closer in ${same} of ${eligible} prompts`
    : "No 2×2 sink at this step";
}

function render() {
  const headId = state.layer * heads + state.head;
  const { sink_mass: mass, count } = census[state.dataset];
  const offset = censusOffset(headId, state.cfg, state.step);
  const start = censusOffset(headId, state.cfg, 0);
  $("step-value").textContent = state.step;
  renderSelector(headId);
  renderBars(mass.subarray(offset, offset + state.step + 1), count.subarray(offset, offset + state.step + 1));
  renderHeatmap(mass.subarray(start, start + packed));
  renderFlip(headId);
}

function bindControls() {
  for (const id of ["layer", "head"]) {
    $(id).addEventListener("change", (event) => {
      const value = event.currentTarget.valueAsNumber;
      state[id] = Number.isFinite(value) ? Math.round(value) : state[id];
      setHead(state.layer, state.head);
    });
  }
  for (const id of ["step", "cfg", "summary"]) {
    $(id).addEventListener("input", (event) => {
      state[id] = id === "summary" ? event.currentTarget.value : Number(event.currentTarget.value);
      render();
    });
  }
  const datasets = document.querySelectorAll("[data-dataset]");
  for (const button of datasets) {
    button.addEventListener("click", () => {
      state.dataset = button.dataset.dataset;
      for (const choice of datasets) choice.setAttribute("aria-pressed", choice === button);
      render();
    });
  }
}

// Heads named on the page: Fig. 4a's anchored head, a layer-29 head whose 1×1 and 2×2 sinks
// hold 62–63% of its attention at step 12, and the periodic-grid head of Appendix E.
const presets = {
  "anchored": { layer: 27, head: 4, step: 4, cfg: 0, dataset: "COCO-96", summary: "early" },
  "early-strong": { layer: 29, head: 7, step: 12, cfg: 0, dataset: "COCO-96", summary: "early" },
  "many-weak": { layer: 2, head: 12, step: 12, cfg: 0, dataset: "COCO-96", summary: "early" },
};

function syncControls() {
  $("step").value = state.step;
  $("cfg").value = state.cfg;
  $("summary").value = state.summary;
  for (const choice of document.querySelectorAll("[data-dataset]")) {
    choice.setAttribute("aria-pressed", choice.dataset.dataset === state.dataset);
  }
}

// Preset links outside the browser can fire before the data loads; start() renders the new state.
for (const trigger of document.querySelectorAll("[data-preset]")) {
  trigger.addEventListener("click", () => {
    Object.assign(state, presets[trigger.dataset.preset]);
    if (!census) return;
    syncControls();
    render();
  });
}

async function start() {
  try {
    const [censusData, flipData] = await Promise.all([loadData("census"), loadData("flip-heads")]);
    census = Object.fromEntries(Object.entries(censusData.index.fields).map(([name, fields]) => [
      name, Object.fromEntries(Object.entries(fields).map(([metric, spec]) => [metric, field(censusData.binary, spec)])),
    ]));
    flip = Object.fromEntries(["s1_cell_mass", "s2_cell_mass", "stays_counts", "stays_score"].map((name) => [
      name, field(flipData.binary, flipData.index.fields[name]),
    ]));
    sourceSides = censusData.index.source_sizes.map(Math.sqrt);
    buildHeadGrid();
    bindControls();
    syncControls();
    render();
    $("explorer").hidden = false;
    $("browser-status").hidden = true;
  } catch (error) {
    $("browser-status").textContent = "The head data could not be loaded. Reload the page to try again.";
    console.error(error);
  }
}

const observer = new IntersectionObserver((entries) => {
  if (!entries.some((entry) => entry.isIntersecting)) return;
  observer.disconnect();
  start();
});
observer.observe($("head-browser"));
