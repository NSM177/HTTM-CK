const RUN_ROOT = "../results/output_light/all_runs";
const SUMMARY_PATH = "../results/output_light/results/summary.csv";
const DATA_META_PATH = "../results/output_light/data/mini-dsv3-tinystories-v1/meta.json";
const ENV_PATH = "../results/output_light/env_report.json";
const MAX_BUDGET_STEPS = 20;
const DEFAULT_RUNS = ["exp01_aux_ntp", "exp02_free_ntp", "exp03_aux_mtp", "exp04_free_mtp"];

const EXPERIMENTS = {
  exp01_aux_ntp: {
    short: "EXP-01", title: "Auxiliary · NTP", balance: "aux", balanceName: "Auxiliary loss",
    mtp: false, depth: 0, alpha: 0.01, gamma: 0, lambda: 0, color: "#6d5ce7"
  },
  exp02_free_ntp: {
    short: "EXP-02", title: "Loss-free · NTP", balance: "loss_free", balanceName: "Loss-free bias",
    mtp: false, depth: 0, alpha: 0.0001, gamma: 0.001, lambda: 0, color: "#e9914b"
  },
  exp03_aux_mtp: {
    short: "EXP-03", title: "Auxiliary · MTP", balance: "aux", balanceName: "Auxiliary loss",
    mtp: true, depth: 2, alpha: 0.01, gamma: 0, lambda: 0.3, color: "#1ca894"
  },
  exp04_free_mtp: {
    short: "EXP-04", title: "Loss-free · MTP", balance: "loss_free", balanceName: "Loss-free bias",
    mtp: true, depth: 2, alpha: 0.0001, gamma: 0.001, lambda: 0.3, color: "#e36576"
  }
};

const METRICS = {
  test_loss: { label: "Test loss", short: "Loss", lowerBetter: true },
  test_ppl: { label: "Test perplexity", short: "PPL", lowerBetter: true },
  test_accuracy: { label: "Next-token accuracy", short: "Độ chính xác", lowerBetter: false }
};

const state = {
  runs: [],
  selected: new Set(DEFAULT_RUNS),
  metric: "test_loss",
  balanceFilter: "all",
  mtpFilter: "all",
  axis: "tokens_seen",
  budgetStep: MAX_BUDGET_STEPS,
  focus: "exp03_aux_mtp",
  meta: null,
  environment: null
};

const $ = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat("vi-VN");
const compactFormat = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 });

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const parseLine = (line) => {
    const cells = [];
    let value = "";
    let quoted = false;
    for (let i = 0; i < line.length; i += 1) {
      const char = line[i];
      if (char === '"' && line[i + 1] === '"' && quoted) {
        value += '"';
        i += 1;
      } else if (char === '"') {
        quoted = !quoted;
      } else if (char === "," && !quoted) {
        cells.push(value);
        value = "";
      } else {
        value += char;
      }
    }
    cells.push(value);
    return cells;
  };
  const headers = parseLine(lines[0]);
  return lines.slice(1).filter(Boolean).map((line) => {
    const cells = parseLine(line);
    return Object.fromEntries(headers.map((header, index) => [header, cells[index] ?? ""]));
  });
}

async function fetchText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} · HTTP ${response.status}`);
  return response.text();
}

async function fetchJson(path) {
  return JSON.parse(await fetchText(path));
}

function parseMetrics(text) {
  return text.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
}

function numberValue(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function matchesFilters(run) {
  const exp = EXPERIMENTS[run.exp_id];
  if (!exp) return false;
  if (state.balanceFilter !== "all" && exp.balance !== state.balanceFilter) return false;
  if (state.mtpFilter === "ntp" && exp.mtp) return false;
  if (state.mtpFilter === "mtp" && !exp.mtp) return false;
  return true;
}

function visibleRuns() {
  return state.runs.filter((run) => state.selected.has(run.exp_id) && matchesFilters(run));
}

function allFilteredRuns() {
  return state.runs.filter(matchesFilters);
}

function metricValue(run) {
  if (state.metric === "test_accuracy") return run.test_accuracy;
  return run[state.metric];
}

function bestRun(runs) {
  const candidates = runs.filter((run) => numberValue(metricValue(run)) !== null);
  if (!candidates.length) return null;
  return candidates.reduce((best, run) => {
    const a = metricValue(run);
    const b = metricValue(best);
    const better = METRICS[state.metric].lowerBetter ? a < b : a > b;
    return better ? run : best;
  });
}

function formatMetric(value, metric = state.metric) {
  if (numberValue(value) === null) return "—";
  if (metric === "test_accuracy") return `${(value * 100).toFixed(2)}%`;
  return Number(value).toFixed(4);
}

function formatTokens(value) {
  if (!Number.isFinite(value)) return "—";
  return `${compactFormat.format(value / 1e6)}M`;
}

function formatSeconds(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const minutes = seconds / 60;
  if (minutes >= 60) return `${(minutes / 60).toFixed(1)} giờ`;
  return `${minutes.toFixed(1)} phút`;
}

function getBudgetTokens() {
  const maxTokens = Math.max(0, ...state.runs.map((run) => run.total_tokens));
  return maxTokens * (state.budgetStep / MAX_BUDGET_STEPS);
}

function latestValAtBudget(run, budget) {
  const points = run.metrics.filter((point) => point.val_loss !== undefined && point.tokens_seen <= budget);
  return points.length ? points[points.length - 1] : null;
}

function runColor(run) {
  return EXPERIMENTS[run.exp_id]?.color || "#8a94a5";
}

function renderSelectors() {
  const host = $("runSelectors");
  host.innerHTML = state.runs.map((run) => {
    const exp = EXPERIMENTS[run.exp_id];
    const checked = state.selected.has(run.exp_id) ? "checked" : "";
    const faded = matchesFilters(run) ? "" : "is-filtered";
    return `<label class="run-option ${faded}" title="${exp.title}">
      <input type="checkbox" value="${run.exp_id}" ${checked} aria-label="Chọn ${exp.title}">
      <span class="run-swatch" style="background:${exp.color}"></span>
      <span class="run-option-text">${exp.short} · ${exp.mtp ? "MTP" : "NTP"} · ${exp.balance === "aux" ? "Aux" : "Free"}</span>
    </label>`;
  }).join("");

  host.querySelectorAll("input[type=checkbox]").forEach((input) => {
    input.addEventListener("change", () => {
      if (input.checked) state.selected.add(input.value);
      else state.selected.delete(input.value);
      renderAll();
    });
  });
}

function renderFocusOptions() {
  const select = $("focusSelect");
  select.innerHTML = state.runs.map((run) => {
    const exp = EXPERIMENTS[run.exp_id];
    return `<option value="${run.exp_id}">${exp.short} · ${exp.title}</option>`;
  }).join("");
  if (!state.runs.some((run) => run.exp_id === state.focus)) {
    state.focus = state.runs[0]?.exp_id || "";
  }
  select.value = state.focus;
}

function renderKpis(runs) {
  $("selectedRunsValue").textContent = `${runs.length} / ${state.runs.length}`;
  $("runCountBadge").textContent = `${runs.length} RUN ĐANG LỌC`;

  const best = bestRun(runs);
  if (best) {
    $("bestMetricValue").textContent = formatMetric(metricValue(best));
    $("bestMetricLabel").textContent = `${EXPERIMENTS[best.exp_id].short} · ${EXPERIMENTS[best.exp_id].title}`;
  } else {
    $("bestMetricValue").textContent = "—";
    $("bestMetricLabel").textContent = "Không có run phù hợp";
  }

  const budget = getBudgetTokens();
  const budgetCandidates = runs.map((run) => ({ run, point: latestValAtBudget(run, budget) }))
    .filter((entry) => entry.point);
  budgetCandidates.sort((a, b) => a.point.val_loss - b.point.val_loss);
  if (budgetCandidates.length) {
    const winner = budgetCandidates[0];
    $("budgetMetricValue").textContent = winner.point.val_loss.toFixed(4);
    $("budgetMetricLabel").textContent = `${EXPERIMENTS[winner.run.exp_id].short} · ${formatTokens(winner.point.tokens_seen)} token`;
  } else {
    $("budgetMetricValue").textContent = "—";
    $("budgetMetricLabel").textContent = "Chưa có validation tại mốc này";
  }

  const throughput = runs.length ? runs.reduce((sum, run) => sum + run.avg_tok_per_s, 0) / runs.length : null;
  $("throughputValue").textContent = throughput === null ? "—" : `${(throughput / 1000).toFixed(1)}k`;
}

function renderQualityChart(runs) {
  const metric = METRICS[state.metric];
  const sorted = runs.filter((run) => numberValue(metricValue(run)) !== null).sort((a, b) => {
    return metric.lowerBetter ? metricValue(a) - metricValue(b) : metricValue(b) - metricValue(a);
  });
  $("qualityChartTitle").textContent = `So sánh ${metric.label.toLowerCase()}`;
  $("qualityChartSubtitle").textContent = "Độ lệch tương đối so với run tốt nhất · dựa trên test";
  $("qualityChart").setAttribute("aria-label", `So sánh ${metric.label} giữa ${sorted.length} thí nghiệm`);
  $("qualityLegend").innerHTML = sorted.map((run) =>
    `<span class="legend-item"><i class="legend-dot" style="background:${runColor(run)}"></i>${EXPERIMENTS[run.exp_id].short}</span>`
  ).join("");

  if (!sorted.length) {
    $("qualityChart").innerHTML = `<div class="empty-state">Chọn ít nhất một run để xem chất lượng test.</div>`;
    return;
  }

  const best = metricValue(sorted[0]);
  const gaps = sorted.map((run) => {
    const value = metricValue(run);
    const gap = metric.lowerBetter ? (value - best) / Math.abs(best) * 100 : (best - value) / Math.abs(best) * 100;
    return { run, value, gap: Math.max(0, gap) };
  });
  const maxGap = Math.max(0.1, ...gaps.map((item) => item.gap)) * 1.12;
  const width = 760;
  const rowHeight = 42;
  const height = Math.max(150, 43 + gaps.length * rowHeight);
  const left = 105;
  const right = 95;
  const chartWidth = width - left - right;
  const lines = [0, .25, .5, .75, 1].map((fraction) => {
    const x = left + fraction * chartWidth;
    return `<line x1="${x}" y1="14" x2="${x}" y2="${height - 13}" class="svg-grid-line"/>
      <text x="${x}" y="${height - 1}" text-anchor="middle" class="svg-axis-text">${(maxGap * fraction).toFixed(2)}%</text>`;
  }).join("");
  const bars = gaps.map(({ run, value, gap }, index) => {
    const y = 24 + index * rowHeight;
    const barWidth = gap === 0 ? 3 : Math.max(4, gap / maxGap * chartWidth);
    const bestLabel = index === 0 ? " · tốt nhất" : "";
    return `<text x="0" y="${y + 13}" class="svg-axis-text" fill="#59657a">${EXPERIMENTS[run.exp_id].short}</text>
      <rect x="${left}" y="${y}" width="${barWidth}" height="17" rx="5" fill="${runColor(run)}" opacity="${index === 0 ? 1 : .78}"/>
      <text x="${Math.min(left + barWidth + 7, width - right + 3)}" y="${y + 12}" class="svg-axis-text">${formatMetric(value)}${bestLabel}</text>`;
  }).join("");
  $("qualityChart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Độ lệch phần trăm so với run tốt nhất">${lines}${bars}</svg>`;
}

function renderTrainingChart(runs) {
  const budget = getBudgetTokens();
  const series = runs.map((run) => ({
    run,
    points: run.metrics.filter((point) => point.val_loss !== undefined && point.tokens_seen <= budget)
  })).filter((item) => item.points.length);
  $("curveDescription").textContent = `Validation loss được cắt tại ${formatTokens(budget)} token; trục ngang có thể đổi sang thời gian.`;
  $("trainingChart").setAttribute("aria-label", `Validation loss theo ${state.axis === "tokens_seen" ? "token" : "thời gian"}`);
  $("trainingLegend").innerHTML = series.map(({ run }) =>
    `<span class="legend-item"><i class="legend-dot" style="background:${runColor(run)}"></i>${EXPERIMENTS[run.exp_id].short}</span>`
  ).join("");

  if (!series.length) {
    $("trainingChart").innerHTML = `<div class="empty-state">Chưa có mốc validation trong ngân sách đã chọn. Hãy tăng ngân sách train.</div>`;
    return;
  }

  const xValue = (point) => state.axis === "tokens_seen" ? point.tokens_seen : point.wallclock_s / 60;
  const allPoints = series.flatMap((item) => item.points);
  const xMax = Math.max(1, ...allPoints.map((point) => xValue(point)));
  const yValues = allPoints.map((point) => point.val_loss);
  let yMin = Math.floor(Math.min(...yValues) * 10) / 10;
  let yMax = Math.ceil(Math.max(...yValues) * 10) / 10;
  if (yMax - yMin < .1) { yMin -= .05; yMax += .05; }

  const width = 900;
  const height = 285;
  const margin = { top: 15, right: 20, bottom: 42, left: 52 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = (value) => margin.left + value / xMax * plotWidth;
  const y = (value) => margin.top + (yMax - value) / (yMax - yMin) * plotHeight;
  const yTicks = 4;
  let grid = "";
  for (let i = 0; i <= yTicks; i += 1) {
    const value = yMin + (yMax - yMin) * i / yTicks;
    const py = y(value);
    grid += `<line x1="${margin.left}" y1="${py}" x2="${width - margin.right}" y2="${py}" class="svg-grid-line"/>
      <text x="${margin.left - 9}" y="${py + 3}" text-anchor="end" class="svg-axis-text">${value.toFixed(2)}</text>`;
  }
  const xTicks = 4;
  for (let i = 0; i <= xTicks; i += 1) {
    const value = xMax * i / xTicks;
    const px = x(value);
    const label = state.axis === "tokens_seen" ? formatTokens(value) : `${value.toFixed(0)}m`;
    grid += `<line x1="${px}" y1="${margin.top}" x2="${px}" y2="${height - margin.bottom}" class="svg-grid-line"/>
      <text x="${px}" y="${height - margin.bottom + 18}" text-anchor="middle" class="svg-axis-text">${label}</text>`;
  }

  const lineSvg = series.map(({ run, points }) => {
    const path = points.map((point, index) => `${index ? "L" : "M"}${x(xValue(point)).toFixed(1)},${y(point.val_loss).toFixed(1)}`).join(" ");
    const circles = points.map((point) => {
      const title = `${EXPERIMENTS[run.exp_id].short} · ${formatTokens(point.tokens_seen)} tokens · ${formatSeconds(point.wallclock_s)} · val loss ${point.val_loss.toFixed(4)}`;
      return `<circle cx="${x(xValue(point)).toFixed(1)}" cy="${y(point.val_loss).toFixed(1)}" r="2.7" fill="${runColor(run)}" class="svg-dot"><title>${title}</title></circle>`;
    }).join("");
    return `<path d="${path}" class="svg-line" stroke="${runColor(run)}"/>${circles}`;
  }).join("");
  const axisTitle = state.axis === "tokens_seen" ? "Tokens seen" : "Wall-clock time (minutes)";
  $("trainingChart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Validation loss comparison">${grid}${lineSvg}
    <text x="${margin.left + plotWidth / 2}" y="${height - 4}" text-anchor="middle" class="svg-axis-title">${axisTitle}</text></svg>`;
}

function deltaForPair(fromRun, toRun) {
  const from = metricValue(fromRun);
  const to = metricValue(toRun);
  if (numberValue(from) === null || numberValue(to) === null || from === 0) return null;
  const improvement = METRICS[state.metric].lowerBetter ? from - to : to - from;
  return { improvement, percent: improvement / Math.abs(from) * 100 };
}

function effectCard(title, tag, fromId, toId, changeLabel, runsById) {
  const from = runsById.get(fromId);
  const to = runsById.get(toId);
  const exp = EXPERIMENTS[toId];
  if (!from || !to) {
    return `<article class="effect-card"><div class="effect-top"><span class="effect-badge">${tag}</span>${title}</div>
      <h3>${changeLabel}</h3><div class="effect-empty">Chọn cả ${EXPERIMENTS[fromId].short} và ${EXPERIMENTS[toId].short} để xem thay đổi.</div></article>`;
  }
  const delta = deltaForPair(from, to);
  if (!delta) return "";
  const improved = delta.improvement > 0;
  const absolute = state.metric === "test_accuracy"
    ? `${delta.improvement >= 0 ? "+" : ""}${(delta.improvement * 100).toFixed(2)} điểm %`
    : `${delta.improvement >= 0 ? "−" : "+"}${Math.abs(delta.improvement).toFixed(4)}`;
  const status = improved ? "cải thiện" : delta.improvement < 0 ? "giảm chất lượng" : "không đổi";
  const pct = `${Math.abs(delta.percent).toFixed(2)}% ${status}`;
  const tone = improved ? "good" : delta.improvement < 0 ? "bad" : "neutral";
  return `<article class="effect-card">
    <div class="effect-top"><span class="effect-badge">${tag}</span>${title}</div>
    <h3>${changeLabel}</h3>
    <div class="effect-delta ${tone}">${absolute}</div>
    <div class="effect-foot">${pct} · ${METRICS[state.metric].short}, ${EXPERIMENTS[fromId].short} → ${exp.short}</div>
  </article>`;
}

function renderEffects(runs) {
  const byId = new Map(runs.map((run) => [run.exp_id, run]));
  const metricLabel = METRICS[state.metric].short;
  $("effectCards").innerHTML = [
    effectCard("THÊM MTP", "A", "exp01_aux_ntp", "exp03_aux_mtp", `Aux · NTP → MTP · ${metricLabel}`, byId),
    effectCard("THÊM MTP", "B", "exp02_free_ntp", "exp04_free_mtp", `Loss-free · NTP → MTP · ${metricLabel}`, byId),
    effectCard("ĐỔI BALANCING", "C", "exp01_aux_ntp", "exp02_free_ntp", `NTP · Aux → Loss-free · ${metricLabel}`, byId),
    effectCard("ĐỔI BALANCING", "D", "exp03_aux_mtp", "exp04_free_mtp", `MTP · Aux → Loss-free · ${metricLabel}`, byId)
  ].join("");
}

function interpolateColor(value, min, max) {
  const ratio = max === min ? .5 : Math.max(0, Math.min(1, (value - min) / (max - min)));
  const stops = [[235, 242, 251], [103, 205, 177], [108, 93, 214]];
  const scaled = ratio * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(scaled));
  const fraction = scaled - index;
  const rgb = stops[index].map((part, channel) => Math.round(part + (stops[index + 1][channel] - part) * fraction));
  return `rgb(${rgb.join(",")})`;
}

function renderHeatmap() {
  const run = state.runs.find((item) => item.exp_id === state.focus);
  const exp = run ? EXPERIMENTS[run.exp_id] : null;
  $("heatmapTitle").textContent = exp ? `${exp.short} · ${exp.title}` : "Tỷ lệ tải theo lớp/expert";
  if (!run?.evaluation?.load_fraction?.length) {
    $("heatmap").innerHTML = `<div class="empty-state">Không có dữ liệu tải expert cho run này.</div>`;
    $("heatmapRange").textContent = "—";
    return;
  }
  const rows = run.evaluation.load_fraction;
  const values = rows.flat();
  const min = Math.min(...values);
  const max = Math.max(...values);
  let html = `<div class="heatmap-grid"><span class="heatmap-axis">Lớp \\ Expert</span>`;
  for (let expert = 0; expert < 8; expert += 1) html += `<span class="heatmap-axis">E${expert + 1}</span>`;
  rows.forEach((row, layer) => {
    html += `<span class="heatmap-row-label">Layer ${layer + 1}</span>`;
    row.forEach((value, expert) => {
      const percent = value * 100;
      html += `<span class="heat-cell" style="background:${interpolateColor(value, min, max)}" title="Layer ${layer + 1}, Expert ${expert + 1}: ${percent.toFixed(2)}%">${percent.toFixed(1)}%</span>`;
    });
  });
  html += "</div>";
  $("heatmap").innerHTML = html;
  $("heatmapRange").textContent = `${(min * 100).toFixed(1)}–${(max * 100).toFixed(1)}%`;

  const maxvio = run.evaluation.maxvio_global || [];
  const avg = maxvio.length ? maxvio.reduce((sum, value) => sum + value, 0) / maxvio.length : null;
  $("routingMaxvio").textContent = avg === null ? "—" : avg.toFixed(4);
  $("routingTailMaxvio").textContent = numberValue(run.maxvio_batch_last10pct)?.toFixed(4) || "—";
  $("routingInsightTitle").textContent = exp.balance === "aux" ? "Auxiliary loss đang hoạt động" : "Bias router đang tự cân bằng";
  $("routingInsightBody").textContent = exp.balance === "aux"
    ? `Run ${exp.short} dùng aux_alpha=${exp.alpha}; router học cách phân tải thông qua loss phụ. Heatmap là routing tổng hợp trên tập test.`
    : `Run ${exp.short} cập nhật expert bias với gamma=${exp.gamma}; vẫn giữ auxiliary loss rất nhỏ (${exp.alpha}). Bias không được cập nhật trong lúc đánh giá.`;
}

function renderFocus() {
  const run = state.runs.find((item) => item.exp_id === state.focus);
  if (!run) return;
  const exp = EXPERIMENTS[run.exp_id];
  $("focusRunName").textContent = `${exp.short} · ${exp.title}`;
  $("focusBalancing").textContent = exp.balanceName;
  $("focusMtp").textContent = exp.mtp ? `Depth ${exp.depth}` : "NTP · 0";
  $("focusPpl").textContent = numberValue(run.test_ppl)?.toFixed(3) || "—";

  const visible = visibleRuns();
  const selectedBest = bestRun(visible);
  const expScore = formatMetric(metricValue(run));
  $("insightTitle").textContent = selectedBest
    ? `${EXPERIMENTS[selectedBest.exp_id].short} đang dẫn đầu`
    : "Chưa chọn thí nghiệm";
  if (!selectedBest) {
    $("insightBody").textContent = "Bật ít nhất một run đang nằm trong bộ lọc để xem so sánh.";
  } else if (selectedBest.exp_id === run.exp_id) {
    $("insightBody").textContent = `${exp.short} là run focus và đang tốt nhất theo ${METRICS[state.metric].label.toLowerCase()} (${expScore}). MTP vẫn có thêm chi phí training; xem biểu đồ thời gian để cân nhắc trade-off.`;
  } else {
    $("insightBody").textContent = `${EXPERIMENTS[selectedBest.exp_id].short} tốt nhất theo ${METRICS[state.metric].label.toLowerCase()} (${formatMetric(metricValue(selectedBest))}). Run focus ${exp.short} đạt ${expScore}.`;
  }
}

function renderTable(runs) {
  const best = bestRun(runs);
  $("tableCount").textContent = `${runs.length} runs`;
  if (!runs.length) {
    $("resultsTable").innerHTML = `<tr><td colspan="9" class="empty-state">Không có run phù hợp với bộ lọc.</td></tr>`;
    return;
  }
  $("resultsTable").innerHTML = runs.slice().sort((a, b) => a.test_loss - b.test_loss).map((run) => {
    const exp = EXPERIMENTS[run.exp_id];
    const testMaxvio = run.evaluation?.maxvio_global?.length
      ? run.evaluation.maxvio_global.reduce((sum, value) => sum + value, 0) / run.evaluation.maxvio_global.length
      : null;
    const bestClass = best?.exp_id === run.exp_id ? "best-cell" : "";
    return `<tr>
      <td><span class="experiment-cell"><i class="table-dot" style="background:${exp.color}"></i>${exp.short} <span style="font-weight:500;color:#8993a4">${exp.title.replace(/^.* · /, "")}</span></span></td>
      <td>${exp.balance === "aux" ? "Aux loss" : "Loss-free"}</td>
      <td><span class="type-pill ${exp.mtp ? "mtp" : ""}">${exp.mtp ? "MTP · D2" : "NTP"}</span></td>
      <td class="${bestClass}">${Number(run.test_loss).toFixed(4)}</td>
      <td>${Number(run.test_ppl).toFixed(4)}</td>
      <td>${numberFormat.format(Math.round(run.avg_tok_per_s))}</td>
      <td>${formatSeconds(run.wallclock_s)}</td>
      <td>${(run.max_mem_alloc_mb / 1024).toFixed(2)} GB</td>
      <td>${testMaxvio === null ? "—" : testMaxvio.toFixed(4)}</td>
    </tr>`;
  }).join("");
}

function renderContext() {
  const meta = state.meta;
  if (meta) {
    const source = meta.dataset === "csv" ? "TinyStories · dữ liệu CSV" : meta.dataset;
    $("datasetName").textContent = `${source || "TinyStories"} · BPE ${numberFormat.format(meta.vocab_size || 0)}`;
    $("trainStories").textContent = numberFormat.format(meta.split_summary?.train?.num_stories || 0);
    $("valStories").textContent = numberFormat.format(meta.split_summary?.val?.num_stories || 0);
    $("testStories").textContent = numberFormat.format(meta.split_summary?.test?.num_stories || 0);
    $("trainTokens").textContent = formatTokens(meta.binaries?.train?.num_tokens || 0);
  }
  const env = state.environment;
  if (env) {
    const devices = env.devices || [];
    $("gpuName").textContent = devices[0]?.name || "GPU không xác định";
    $("gpuCount").textContent = `${devices.length} ×`;
    $("gpuMemory").textContent = devices[0]?.vram_gb ? `${devices[0].vram_gb} GB` : "—";
    $("ramValue").textContent = env.ram_gb ? `${env.ram_gb} GB` : "—";
    $("torchVersion").textContent = env.torch || "—";
  }
}

function renderAll() {
  const runs = visibleRuns();
  renderSelectors();
  renderKpis(runs);
  renderQualityChart(runs);
  renderTrainingChart(runs);
  renderEffects(runs);
  renderFocus();
  renderHeatmap();
  renderTable(runs);
  $("budgetOutput").textContent = `${compactFormat.format(getBudgetTokens() / 1e6)}M token`;
}

function setBudgetFromRange() {
  const value = Number($("budgetRange").value);
  state.budgetStep = Math.max(1, Math.min(MAX_BUDGET_STEPS, value));
  renderAll();
}

function setupControls() {
  $("balancingFilter").addEventListener("change", (event) => {
    state.balanceFilter = event.target.value;
    renderAll();
  });
  $("mtpFilter").addEventListener("change", (event) => {
    state.mtpFilter = event.target.value;
    renderAll();
  });
  $("metricSelect").addEventListener("change", (event) => {
    state.metric = event.target.value;
    renderAll();
  });
  $("budgetRange").addEventListener("input", setBudgetFromRange);
  $("focusSelect").addEventListener("change", (event) => {
    state.focus = event.target.value;
    renderAll();
  });
  $("axisTokens").addEventListener("click", () => {
    state.axis = "tokens_seen";
    $("axisTokens").classList.add("active");
    $("axisTime").classList.remove("active");
    renderTrainingChart(visibleRuns());
  });
  $("axisTime").addEventListener("click", () => {
    state.axis = "wallclock_s";
    $("axisTime").classList.add("active");
    $("axisTokens").classList.remove("active");
    renderTrainingChart(visibleRuns());
  });
  $("selectAll").addEventListener("click", () => {
    allFilteredRuns().forEach((run) => state.selected.add(run.exp_id));
    renderAll();
  });
  $("resetControls").addEventListener("click", () => {
    state.selected = new Set(DEFAULT_RUNS);
    state.metric = "test_loss";
    state.balanceFilter = "all";
    state.mtpFilter = "all";
    state.axis = "tokens_seen";
    state.budgetStep = MAX_BUDGET_STEPS;
    state.focus = "exp03_aux_mtp";
    $("balancingFilter").value = "all";
    $("mtpFilter").value = "all";
    $("metricSelect").value = "test_loss";
    $("budgetRange").value = String(MAX_BUDGET_STEPS);
    $("axisTokens").classList.add("active");
    $("axisTime").classList.remove("active");
    renderAll();
  });
}

async function loadDashboard() {
  const status = $("dataStatus");
  try {
    const [csv, meta, environment] = await Promise.all([
      fetchText(SUMMARY_PATH),
      fetchJson(DATA_META_PATH),
      fetchJson(ENV_PATH)
    ]);
    const rows = parseCsv(csv);
    if (!rows.length) throw new Error("summary.csv không có dòng kết quả nào.");

    const loadedRuns = await Promise.all(rows.map(async (row) => {
      if (!EXPERIMENTS[row.exp_id]) return null;
      const runPath = `${RUN_ROOT}/${encodeURIComponent(row.run_dir)}`;
      const [summary, evaluation, metricsText] = await Promise.all([
        fetchJson(`${runPath}/summary.json`),
        fetchJson(`${runPath}/eval_test.json`),
        fetchText(`${runPath}/metrics.jsonl`)
      ]);
      return {
        ...row,
        ...summary,
        exp_id: row.exp_id,
        run_dir: row.run_dir,
        test_loss: numberValue(row.test_loss) ?? evaluation.val_loss,
        test_ppl: numberValue(row.test_ppl) ?? evaluation.ppl,
        test_accuracy: evaluation.acc_k?.[0] ?? null,
        total_tokens: numberValue(row.total_tokens) ?? summary.total_tokens,
        wallclock_s: numberValue(row.wallclock_s) ?? summary.wallclock_s,
        avg_tok_per_s: numberValue(row.avg_tok_per_s) ?? summary.avg_tok_per_s,
        max_mem_alloc_mb: numberValue(row.max_mem_alloc_mb) ?? summary.max_mem_alloc_mb,
        maxvio_batch_mean: numberValue(row.maxvio_batch_mean) ?? summary.maxvio_batch_mean,
        maxvio_batch_last10pct: numberValue(row.maxvio_batch_last10pct) ?? summary.maxvio_batch_last10pct,
        evaluation,
        metrics: parseMetrics(metricsText)
      };
    }));

    state.runs = loadedRuns.filter(Boolean);
    state.meta = meta;
    state.environment = environment;
    if (!state.runs.length) throw new Error("Không tìm thấy run nào khớp với experiment dashboard hỗ trợ.");
    state.selected = new Set(state.runs.map((run) => run.exp_id));
    if (!state.runs.some((run) => run.exp_id === state.focus)) state.focus = state.runs[0].exp_id;
    renderFocusOptions();
    renderContext();
    renderAll();
    status.textContent = `${state.runs.length} run · dữ liệu đã tải`;
  } catch (error) {
    status.textContent = "Không tải được dữ liệu";
    $("loadError").hidden = false;
    $("loadError").innerHTML = `<strong>Không mở được dữ liệu kết quả.</strong><br>${String(error.message || error)}<br>
      Hãy chạy web server từ thư mục gốc repository để trình duyệt có thể đọc file results.`;
    $("qualityChart").innerHTML = `<div class="empty-state">Không có dữ liệu để vẽ.</div>`;
  }
}

setupControls();
loadDashboard();
