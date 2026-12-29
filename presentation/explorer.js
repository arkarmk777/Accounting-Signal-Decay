const el = (id) => document.getElementById(id);
const pct = (x) => (x > 0 ? "+" : "") + Number(x).toFixed(2) + "%";
const names = Object.fromEntries(data.replication.map((r) => [r.signal, r.formula.replaceAll(" / ", "/")]));
function update() {
  const match = (r) => r.universe === el("universe").value && r.weight === el("weight").value;
  const rows = data.signals.filter(match).sort((a, b) => b.alpha - a.alpha);
  const comp = data.composites.find(match),
    boot = data.bootstrap.find(match);
  const pass = (r) => r.adjusted_p !== "" && +r.adjusted_p < 0.05;
  el("alpha").textContent = pct(comp.c4_alpha);
  el("tstat").textContent = "Newey–West t = " + (+comp.c4_t).toFixed(2);
  el("positive").textContent = rows.filter((r) => +r.alpha > 0).length + " / " + rows.length;
  el("passed").textContent = rows.filter(pass).length + " / " + boot.n_signals;
  const cov = data.coverage.find(match);
  el("explain").textContent = +cov.incomplete_months
    ? "Coverage varies for " +
      cov.incomplete_months +
      " months. The composite averages " +
      cov.min_active +
      " to " +
      cov.max_active +
      " available signals. Holding the same " +
      cov.fixed_count +
      " throughout gives " +
      pct(cov.fixed_alpha) +
      " (t = " +
      (+cov.fixed_t).toFixed(2) +
      "). Only complete histories enter the bootstrap."
    : "All " +
      rows.length +
      " signals have " +
      comp.months +
      " monthly observations. The composite averages their signed returns.";
  const body = el("scores");
  body.replaceChildren();
  const query = el("search").value.toLowerCase().trim();
  const visible = rows.filter((r) => {
    const ref = data.replication.find((item) => item.signal === r.signal);
    return [r.signal, names[r.signal], ref.category].join(" ").toLowerCase().includes(query);
  });
  const pValue = (r) => (r.adjusted_p === "" ? Infinity : +r.adjusted_p);
  const order = {
    alpha: (a, b) => b.alpha - a.alpha,
    nw: (a, b) => b.nw_t - a.nw_t,
    p: (a, b) => pValue(a) - pValue(b),
    signal: (a, b) => a.signal.localeCompare(b.signal),
  };
  visible.sort(order[el("sort").value]);
  el("counter").textContent = visible.length + " of " + rows.length + " shown";
  el("save").disabled = !visible.length;
  el("save").onclick = () => downloadCSV(visible);
  visible.forEach((r) => {
    const tr = body.insertRow();
    if (pass(r)) tr.className = "pass";
    const label = tr.insertCell(),
      code = document.createElement("small");
    code.textContent = r.signal.toUpperCase();
    label.append(code, names[r.signal]);
    const plot = tr.insertCell(),
      track = document.createElement("div"),
      bar = document.createElement("div");
    plot.className = "plot";
    track.className = "track";
    bar.className = "bar";
    bar.style.left = 50 + Math.min(0, r.alpha * 25) + "%";
    bar.style.width = Math.abs(r.alpha * 25) + "%";
    bar.style.background = pass(r) ? "#007866" : r.alpha >= 0 ? "#507891" : "#b54d2e";
    track.append(bar);
    plot.append(track);
    tr.insertCell().textContent = r.months;
    tr.insertCell().textContent = pct(r.alpha);
    tr.insertCell().textContent = (+r.nw_t).toFixed(2);
    tr.insertCell().textContent = r.adjusted_p === "" ? "—" : (+r.adjusted_p).toFixed(4);
  });
}
el("search").oninput = el("sort").onchange = update;
function scenario() {
  const model = data.models[el("rebalance").value];
  const cost = +el("cost").value,
    fee = +el("fee").value;
  const afterTrading = model.gross - (model.slope * cost) / 100;
  const net = afterTrading - fee / 12;
  el("net").textContent = pct(net);
  el("net").style.color = net >= 0 ? "var(--green)" : "var(--red)";
  el("costLabel").textContent = cost + " bps";
  el("feeLabel").textContent = fee.toFixed(1) + "%";
  const [v0, v50, v100] = model.variance,
    z = cost / 50;
  const variance = (v0 * (z - 1) * (z - 2)) / 2 - v50 * z * (z - 2) + (v100 * z * (z - 1)) / 2;
  el("detail").textContent =
    "Net monthly alpha · NW t = " + (net / Math.sqrt(variance)).toFixed(2) + " · Gross " + pct(model.gross);
  heatmap();
  el("threshold").textContent = "Break-even borrow " + (12 * afterTrading).toFixed(1) + "%/yr";
}
for (const id of ["universe", "weight"]) el(id).onchange = update;
for (const id of ["rebalance", "cost", "fee"]) el(id).oninput = scenario;
el("reset").onclick = () => {
  el("rebalance").value = "annual";
  el("cost").value = 50;
  el("fee").value = 0.5;
  scenario();
};
function row(target, values, style = "") {
  const tr = el(target).insertRow();
  tr.className = style;
  for (const value of values) tr.insertCell().textContent = value;
  return tr;
}
function robust() {
  const mode = el("comparison").value;
  const tests = data.sensitivity;
  const base = tests.filter((r) => r.family === "proxy_ew" && r.start === "2014-01");
  const main = base.find((r) => r.statistic === "OLS" && +r.block_months === 1);
  const later = tests.find((r) => r.start === "2017-01" && +r.block_months === 1);
  const vw = tests.find((r) => r.family === "proxy_vw");
  let lines;
  if (mode === "core") {
    lines = [
      ["Equal · 2014–25", main],
      ["Value · 2014–25", vw],
      ["Equal · 2017–25", later],
      ["Value · 2017–25", tests.find((r) => r.family === "proxy_vw" && r.start === "2017-01")],
    ];
    el("method").textContent =
      "Each weighting and window uses its own 20-signal OLS bootstrap. January 2017 starts the publication year.";
  } else if (mode === "families") {
    lines = [
      ["Proxy · equal", main],
      ["Proxy · both", tests.find((r) => r.family === "proxy_both")],
      ["All universes", tests.find((r) => r.family === "all_both")],
    ].map(([name, r]) => [name + " (" + r.series + ")", r]);
    el("method").textContent =
      "The target stays equal-weighted S08. The maximum expands to both weightings, then all four universes. Only complete histories enter.";
  } else {
    lines = (
      mode === "methods"
        ? base.filter((r) => [1, 6].includes(+r.block_months))
        : tests.filter((r) => r.statistic === "OLS" && r.family === "proxy_ew")
    ).map((r) => [
      (mode === "methods" ? r.statistic : r.start.slice(0, 4) + "–25") + " · " + r.block_months + " mo",
      r,
    ]);
    el("method").textContent =
      "Each draw samples the same months for all 20 signals. One month means individual draws. Longer blocks wrap around the sample. NW4 uses four-lag Newey–West t throughout.";
  }
  el("sensitivity").replaceChildren();
  for (const [name, r] of lines)
    row(
      "sensitivity",
      [name, pct(r.alpha), (+r.adjusted_p).toFixed(4)],
      +r.adjusted_p < 0.05 ? "pass" : "",
    );
  el("interpret").textContent =
    lines.filter(([, r]) => +r.adjusted_p < 0.05).length +
    " of " +
    lines.length +
    " rows pass the 5% threshold, shown in green. Each uses 10,000 joint draws.";
}
function selection() {
  const winners = data.selection.filter((r) => r.portfolio === "winner");
  const id = winners[0].selected;
  el("pick").textContent = names[id] + " ranks first in the selection window";
  for (const r of winners.slice(0, 2))
    row("periods", [
      r.start.slice(0, 4) + "–" + r.end.slice(2, 4),
      r.rank,
      pct(r.alpha),
      (+r.nw_t).toFixed(2),
    ]);
  const full = data.selection.filter((r) => r.period === "full");
  const summary = (key) => {
    const r = full.find((x) => x.portfolio === key);
    return pct(r.alpha) + " (t = " + (+r.nw_t).toFixed(2) + ")";
  };
  el("leaveout").textContent =
    "Across 2014–2025, composite alpha is " +
    summary("composite") +
    " with all signals and " +
    summary("excluding_winner") +
    " without " +
    id.toUpperCase() +
    ".";
}
function heatmap() {
  const model = data.models[el("rebalance").value];
  el("heatRows").replaceChildren();
  for (const c of [10, 25, 38, 50, 82, 100]) {
    const tr = row("heatRows", [c + " bps"]);
    for (const b of [0.5, 2, 5, 8, 12]) {
      const cell = tr.insertCell(),
        button = document.createElement("button");
      const a = model.gross - (model.slope * c) / 100 - b / 12;
      cell.style.backgroundColor =
        (a >= 0 ? "rgba(28,161,126," : "rgba(202,87,49,") + Math.min(0.41, 0.06 + Math.abs(a) * 0.33) + ")";
      button.textContent = pct(a);
      button.setAttribute("aria-label", c + " bps, " + b + "% borrow, " + pct(a) + " monthly alpha");
      button.setAttribute("aria-pressed", +el("cost").value === c && +el("fee").value === b);
      button.onclick = () => {
        el("cost").value = c;
        el("fee").value = b;
        scenario();
        el("heatRows").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
        el("net").scrollIntoView({ block: "center" });
      };
      cell.append(button);
    }
  }
}
function riskPanels() {
  const net = data.risk.find((r) => r.scenario === "net" && r.period === "full");
  for (const [name, key] of [
    ["Max drawdown", "drawdown_pct"],
    ["Worst month", "worst_pct"],
    ["Volatility / year", "vol_ann_pct"],
    ["Sharpe / year", "sharpe_ann"],
    ["Monthly VaR 95%", "var95_pct"],
    ["Expected shortfall", "es95_pct"],
  ]) {
    const card = document.createElement("div"),
      value = document.createElement("strong");
    value.textContent = (+net[key]).toFixed(2) + (key === "sharpe_ann" ? "" : "%");
    card.append(name, value);
    el("riskCards").append(card);
  }
  for (const r of data.risk) {
    const label =
      { gross: "Gross", net: "Net", higher_borrow: "Net at 2%" }[r.scenario] +
      (r.period === "full" ? " · 2014–25" : " · 2023–25");
    row("riskCases", [label, pct(r.alpha), (+r.nw_t).toFixed(2), (+r.drawdown_pct).toFixed(2) + "%"]);
  }
  for (const r of data.risk_states) row("states", [r.state, r.months, pct(r.mean_pct), pct(r.worst_pct)]);
}
function draw() {
  const series = data.risk_path,
    svg = el("seriesChart"),
    slider = el("scrub");
  const what = el("measure").value,
    rolling = ["alpha", "vol", "sharpe"].includes(what);
  const key = rolling ? what + "_" + el("span").value : what;
  el("spanLabel").style.display = rolling ? "grid" : "none";
  const units = {
    wealth: "Compounded wealth from $1 at the start of 2014.",
    drawdown_pct: "Decline from the highest wealth reached, including the initial $1.",
    alpha: "Monthly Carhart intercept fitted over each trailing window. Short estimates can be noisy.",
    vol: "Trailing standard deviation of monthly net spreads, annualized.",
    sharpe: "Trailing annualized mean divided by annualized volatility of the net spread.",
  };
  el("units").textContent = units[what];
  const start = series.findIndex((r) => r[key] !== ""),
    last = series.length - 1;
  slider.min = start;
  slider.max = last;
  const i = Math.max(start, +slider.value);
  const vals = series.map((r) => +r[key]);
  const W = Math.max(280, Math.floor(svg.getBoundingClientRect().width)),
    H = W < 500 ? 205 : 258;
  const base = what === "wealth" ? 1 : 0;
  const low = Math.min(base, ...vals.slice(start)),
    high = Math.max(base, ...vals.slice(start));
  const x = (j) => 57 + ((W - 76) * j) / last,
    y = (v) => H - 30 - ((v - low) / Math.max(high - low, 1e-8)) * (H - 54);
  const format = (v) =>
    what === "wealth" ? "$" + v.toFixed(2) : v.toFixed(2) + (what === "sharpe" ? "" : "%");
  const color = what === "drawdown_pct" ? "#ac4732" : "#007866";
  const points = vals
    .slice(start)
    .map((v, j) => x(j + start) + "," + y(v))
    .join(" ");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("aria-label", units[what]);
  svg.replaceChildren();
  function add(tag, attr, content) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attr)) node.setAttribute(k, v);
    if (content !== undefined) node.textContent = content;
    svg.append(node);
  }
  for (let j = 0; j <= 4; j++) {
    const v = low + ((high - low) * j) / 4;
    add("line", { x1: x(0), x2: x(last), y1: y(v), y2: y(v), stroke: "#dbe6e4" });
    add("text", { x: 51, y: y(v) + 4, "font-size": 11, fill: "#486273", "text-anchor": "end" }, format(v));
  }
  for (let j = 0; j < last; j += W < 500 ? 48 : 24)
    add(
      "text",
      { x: x(j), y: H - 8, fill: "#486273", "font-size": 12, "text-anchor": "middle" },
      series[j].month.slice(0, 4),
    );
  add("line", {
    x1: x(0),
    x2: x(last),
    y1: y(base),
    y2: y(base),
    stroke: "#799399",
    "stroke-dasharray": "4 4",
  });
  add("polygon", {
    points: x(start) + "," + y(base) + " " + points + " " + x(last) + "," + y(base),
    fill: color,
    opacity: 0.08,
  });
  add("polyline", { points, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" });
  add("line", { x1: x(i), x2: x(i), y1: 18, y2: H - 28, stroke: "#486273", "stroke-dasharray": "3 3" });
  add("circle", { cx: x(i), cy: y(vals[i]), r: 4, fill: color });
  el("readout").textContent = series[i].month + "   /   " + format(vals[i]);
  slider.setAttribute("aria-valuetext", el("readout").textContent);
}
function inspect(e) {
  const box = el("seriesChart").getBoundingClientRect();
  el("scrub").value = Math.round(
    ((e.clientX - box.left - 57) / (box.width - 76)) * (data.risk_path.length - 1),
  );
  draw();
}
el("seriesChart").onpointermove = inspect;
el("seriesChart").onclick = inspect;
el("comparison").onchange = robust;
el("measure").onchange = el("span").onchange = el("scrub").oninput = draw;
window.addEventListener("resize", () => {
  if (!el("risk").hidden) draw();
});
const industry = data.industry.find((r) => r.strategy.includes("FF12"));
const publication = data.windows.find(
  (r) => r.strategy.startsWith("Composite") && r.period.startsWith("2017"),
);
el("checks").textContent =
  "In the equal-weighted proxy, sorting within industries gives S08 a monthly alpha of " +
  pct(industry.c4_alpha) +
  " (t = " +
  (+industry.c4_t).toFixed(2) +
  "). The rising-rate difference has t = " +
  (+data.regimes[0].t_diff).toFixed(2) +
  ". Across all 20 signals, composite alpha from 2017 onward is " +
  pct(publication.c4_alpha) +
  " (t = " +
  (+publication.c4_t).toFixed(2) +
  ").";
riskPanels();
selection();
robust();
draw();

const benchmark = data.benchmark[0];
el("benchmark").textContent =
  "The value-weighted proxy and IWM have a monthly return correlation of " +
  (+benchmark.correlation).toFixed(3) +
  " and annualized tracking error of " +
  (+benchmark.tracking_error_ann_pct).toFixed(2) +
  "%.";
el("shortShare").textContent =
  "With annual rebalancing the short side contributes " +
  Math.round((-100 * data.legs[1].c4_alpha_pct_m) / data.legs[2].c4_alpha_pct_m) +
  "% of gross alpha.";
update();
scenario();
// The landing comparison uses four separately estimated 20-signal families.
const designs = data.sensitivity
  .filter(
    (r) => ["proxy_ew", "proxy_vw"].includes(r.family) && r.statistic === "OLS" && +r.block_months === 1,
  )
  .sort((a, b) => a.start.localeCompare(b.start));
function overview() {
  const selected = designs.find(
    (r) => r.start === el("period").value && r.family === el("focusWeight").value,
  );
  const pass = +selected.adjusted_p < 0.05;
  el("focusAlpha").textContent = pct(selected.alpha);
  el("focusT").textContent = (+selected.nw_t).toFixed(2);
  el("focusP").textContent = (+selected.adjusted_p).toFixed(4);
  el("verdict").textContent = pass
    ? "Passes the 5% family-wise threshold"
    : "Above the 5% threshold after adjustment";
  el("verdict").style.color = pass ? "#9de8c7" : "#ffcf9d";
  el("sample").textContent =
    selected.months + " months · " + selected.series + " signals · Newey–West t, four lags";
  [...el("compareRows").children].forEach((button, i) =>
    button.setAttribute("aria-pressed", designs[i] === selected),
  );
}
function comparisonRows() {
  for (const d of designs) {
    const button = document.createElement("button");
    button.className = "caseline";
    const name = document.createElement("span");
    name.textContent = d.start.slice(0, 4) + "–25 · " + (d.family === "proxy_ew" ? "Equal" : "Value");
    button.append(name);
    for (const [axis, number, display] of [
      ["width", +d.alpha / 1.3, pct(d.alpha)],
      ["left", +d.adjusted_p / 0.8, (+d.adjusted_p).toFixed(4)],
    ]) {
      const cell = document.createElement("span"),
        bar = document.createElement("i"),
        mark = document.createElement("em"),
        label = document.createElement("b");
      cell.className = "barcell";
      label.textContent = display;
      mark.style[axis] = Math.max(0, Math.min(number, 1)) * 100 + "%";
      if (axis === "left" && +d.adjusted_p < 0.05) mark.style.background = "var(--green)";
      bar.append(mark);
      cell.append(bar, label);
      button.append(cell);
    }
    button.onclick = () => {
      el("period").value = d.start;
      el("focusWeight").value = d.family;
      overview();
      el("experiment").scrollIntoView({ block: "nearest" });
    };
    el("compareRows").append(button);
  }
  el("period").onchange = el("focusWeight").onchange = overview;
  overview();
}
function contextPanels() {
  el("replicaSummary").textContent =
    "Across the 20 published estimates for 1963–2013, the signed alpha correlation was " +
    data.fit.correlation.toFixed(3) +
    ". Mean absolute error was " +
    data.fit.error.toFixed(2) +
    " basis points per month.";
  for (const r of data.replication)
    row("replicas", [
      r.signal.toUpperCase(),
      pct(r.paper_alpha),
      pct(r.replica_alpha),
      ((r.replica_alpha - r.paper_alpha) * 100).toFixed(1),
    ]);
  const base = data.lending.find((r) => r.scenario === "flat"),
    high = data.lending.find((r) => r.scenario === "severe");
  el("costSummary").textContent =
    "With annual rebalancing and 50 bps one-way costs, raising assumed yearly borrow from 0.5% to 12% for the smallest quarter of shorted firms reduces estimated monthly alpha from " +
    pct(base.alpha) +
    " to " +
    pct(high.alpha) +
    ".";
  const labels = { flat: "0.5% fee", expensive: "5% fee", severe: "12% fee", unavailable: "Unavailable" };
  for (const r of data.lending)
    row("loanRows", [
      labels[r.scenario],
      (+r.weighted_fee_pct).toFixed(2) + "%",
      (+r.turnover_pct).toFixed(1) + "%",
      pct(r.alpha),
      (+r.nw_t).toFixed(2),
      pct(r.drawdown_pct),
    ]);
  el("omitted").textContent =
    "Excluding these companies removes an average of " +
    (+data.lending.find((r) => r.scenario === "unavailable").omitted_pct).toFixed(2) +
    "% of short weight before reallocation. This changes the portfolio itself. Size is a stress assumption. Actual loan quotes were unavailable.";
}
function navigate() {
  const pages = ["overview", "signals", "validation", "case", "risk"];
  const selected = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
  for (const name of pages) {
    el(name).hidden = name !== selected;
    const link = document.querySelector('nav a[href="#' + name + '"]');
    if (name === selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  el("grid").hidden = el("loan").hidden = selected !== "case";
  if (selected === "risk") draw();
  document.title = document.querySelector("nav [aria-current]").textContent + " | Accounting Signal Decay";
  window.scrollTo(0, 0);
}
function downloadCSV(records) {
  if (!records.length) return;
  const fields = Object.keys(records[0]);
  const csv = [fields, ...records.map((r) => fields.map((k) => r[k]))]
    .map((line) => line.map((v) => '"' + String(v).replaceAll('"', '""') + '"').join(","))
    .join("\r\n");
  const url = "data:text/csv;charset=utf-8," + encodeURIComponent(csv);
  const link = document.createElement("a");
  link.href = url;
  link.download = el("universe").value + "-" + el("weight").value + "-signals.csv";
  link.click();
}
comparisonRows();
contextPanels();
window.addEventListener("hashchange", navigate);
navigate();
