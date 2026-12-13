const MODEL_META = {
  exp01_aux_ntp: { short: "EXP-01", bal: "Aux loss (α=0.01)", isFree: false, mtp: "NTP (D=0)", hasMtp: false },
  exp02_free_ntp: { short: "EXP-02", bal: "Loss-free (γ=1e-3)", isFree: true, mtp: "NTP (D=0)", hasMtp: false },
  exp03_aux_mtp: { short: "EXP-03", bal: "Aux loss (α=0.01)", isFree: false, mtp: "MTP (D=2)", hasMtp: true },
  exp04_free_mtp: { short: "EXP-04", bal: "Loss-free (γ=1e-3)", isFree: true, mtp: "MTP (D=2)", hasMtp: true }
};

const state = {
  catalog: [],
  selectedModel: "exp04_free_mtp",
  traceData: null,
  stepIndex: 0,
  timer: null,
  running: false
};

const $ = (id) => document.getElementById(id);

function showError(msg) {
  const el = $("errorBanner");
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.hidden = false;
  }
}

function stopPlayback() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
  $("playBtn").textContent = "▶ Tự chạy";
}

function setRunning(mode) {
  state.running = Boolean(mode);
  $("traceBtn").disabled = state.running;
  $("compareBtn").disabled = state.running;
  $("traceBtn").textContent = mode === "trace" ? "◌ Đang chạy model…" : "▶ Trực quan hóa sinh token";
  $("compareBtn").textContent = mode === "compare" ? "◌ Đang chạy cả 4 model…" : "⇄ So sánh cả 4 model";
}

function formatToken(text) {
  if (!text) return "∅";
  return text.replace(/\n/g, "↵").replace(/^ /, "·");
}

function getOptions() {
  return {
    prompt: $("promptInput").value,
    max_new_tokens: Number($("maxTokensSelect").value),
    temperature: 0.8,
    top_k: Number($("topKSelect").value),
    seed: 42
  };
}

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function renderModelCards() {
  const host = $("modelCards");
  host.replaceChildren();
  state.catalog.forEach((item) => {
    const meta = MODEL_META[item.id] || { short: item.id, bal: "", isFree: false, mtp: "", hasMtp: false };
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `model-card${item.id === state.selectedModel ? " is-selected" : ""}`;
    btn.disabled = !item.available;

    const pplText = Number.isFinite(item.test_ppl) ? `PPL ${item.test_ppl.toFixed(2)}` : "";
    btn.innerHTML = `
      <div class="model-card-top">
        <span class="model-card-id">${meta.short}</span>
        <span class="model-card-ppl">${item.available ? pplText : "Thiếu ckpt"}</span>
      </div>
      <div class="model-card-tags">
        <span class="tag${meta.isFree ? " tag-free" : ""}">${meta.bal}</span>
        <span class="tag${meta.hasMtp ? " tag-mtp" : ""}">${meta.mtp}</span>
      </div>
    `;
    btn.addEventListener("click", () => {
      state.selectedModel = item.id;
      renderModelCards();
    });
    host.append(btn);
  });
}

function renderTraceStep(index) {
  const data = state.traceData;
  if (!data || !data.steps.length) return;
  const idx = Math.max(0, Math.min(data.steps.length - 1, index));
  state.stepIndex = idx;
  const step = data.steps[idx];

  $("activeModelBadge").textContent = data.model_label;
  $("traceTiming").textContent = `${data.steps.length} bước · ${data.elapsed_seconds.toFixed(2)}s (${data.device})`;
  $("stepCounter").textContent = `Bước ${step.step} / ${data.steps.length}`;
  $("prevStepBtn").disabled = idx === 0;
  $("nextStepBtn").disabled = idx === data.steps.length - 1;

  // Story preview up to current step
  const storyHost = $("storyText");
  storyHost.replaceChildren();
  const sPrompt = document.createElement("span");
  sPrompt.className = "story-prompt";
  sPrompt.textContent = data.prompt;
  storyHost.append(sPrompt);

  if (idx > 0) {
    const sPast = document.createElement("span");
    sPast.className = "story-past";
    sPast.textContent = data.steps.slice(0, idx).map((s) => s.text).join("");
    storyHost.append(sPast);
  }
  const sCurr = document.createElement("span");
  sCurr.className = "story-current";
  sCurr.textContent = step.text;
  storyHost.append(sCurr);

  // Stage 1: Token Timeline
  $("tokenCountBadge").textContent = `${data.prompt_tokens.length} prompt + ${data.steps.length} mới`;
  const timeline = $("tokenTimeline");
  timeline.replaceChildren();

  data.prompt_tokens.forEach((tok) => {
    const span = document.createElement("span");
    span.className = "tok-chip tok-prompt";
    span.innerHTML = `${formatToken(tok.text)}<small>#${tok.id}</small>`;
    span.title = `Prompt token #${tok.id}: ${JSON.stringify(tok.text)}`;
    timeline.append(span);
  });

  data.steps.forEach((s, sIdx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `tok-chip tok-gen${sIdx === idx ? " is-active" : ""}${sIdx < idx ? " is-past" : ""}`;
    btn.innerHTML = `${formatToken(s.text)}<small>#${s.token_id}</small>`;
    btn.title = `Bước ${s.step}: ${JSON.stringify(s.text)} · p=${(s.prob * 100).toFixed(1)}%`;
    btn.addEventListener("click", () => {
      stopPlayback();
      renderTraceStep(sIdx);
    });
    timeline.append(btn);
  });

  // Stage 2: MoE Routing (4 layers x 8 routed + 1 shared)
  $("balancingPill").textContent = data.balancing === "loss_free" ? "Aux-Loss-Free (bias động)" : "Aux Loss (b = 0)";
  const routingHost = $("routingLayers");
  routingHost.replaceChildren();

  step.routing.forEach((layer) => {
    const row = document.createElement("div");
    row.className = "layer-row";

    const tag = document.createElement("span");
    tag.className = "layer-tag";
    tag.textContent = `Lớp ${layer.layer}`;
    row.append(tag);

    const shared = document.createElement("span");
    shared.className = "shared-pill";
    shared.textContent = "S1";
    shared.title = "Shared Expert (luôn kích hoạt cho mọi token)";
    row.append(shared);

    const strip = document.createElement("div");
    strip.className = "experts-strip";
    for (let e = 0; e < layer.scores.length; e += 1) {
      const rank = layer.topk_idx.indexOf(e);
      const box = document.createElement("span");
      box.className = `expert-box${rank >= 0 ? " is-chosen" : ""}`;
      const sVal = layer.scores[e];
      const bVal = layer.bias[e];
      const wVal = rank >= 0 ? layer.topk_weight[rank] : null;
      box.textContent = rank >= 0 ? `E${e + 1} · ${(wVal * 100).toFixed(0)}%` : `E${e + 1}`;
      box.title = `Routed Expert E${e + 1}\nĐiểm gốc s = ${sVal.toFixed(4)}\nBias b = ${bVal >= 0 ? "+" : ""}${bVal.toFixed(4)}\nĐiểm chọn (s+b) = ${(sVal + bVal).toFixed(4)}${wVal !== null ? `\nTrọng số đầu ra g = ${(wVal * 100).toFixed(1)}%` : ""}`;
      strip.append(box);
    }
    row.append(strip);

    if (layer.bias_changed_selection) {
      const badge = document.createElement("span");
      badge.className = "bias-badge";
      badge.textContent = "⚡ Bias đổi Top-2";
      row.append(badge);
    }
    routingHost.append(row);
  });

  // Stage 3: Top-5 Candidate Probabilities + Exact Formula & Inverse-CDF Visualization
  $("entropyPill").textContent = `Entropy ${step.entropy.toFixed(2)} nats`;
  const samp = step.sampling || {};
  const formulaHost = $("samplingFormula");
  const cdfHost = $("cdfVisual");

  if (samp.mode === "greedy") {
    formulaHost.innerHTML = `
      <div class="formula-line"><strong>Chế độ Greedy (T = ${samp.temperature}, Top-K = ${samp.top_k}):</strong>
        <code>y = argmax<sub>i</sub> z<sub>i</sub></code> (luôn chọn token có logit &amp; xác suất cao nhất).
      </div>
    `;
    cdfHost.replaceChildren();
    cdfHost.hidden = true;
  } else {
    formulaHost.innerHTML = `
      <div class="formula-line"><strong>1) Xác suất Top-${samp.top_k} (T = ${samp.temperature}):</strong>
        <code>p<sub>i</sub> = exp(z<sub>i</sub> / ${samp.temperature}) / Σ<sub>j∈Top-${samp.top_k}</sub> exp(z<sub>j</sub> / ${samp.temperature})</code>
      </div>
      <div class="formula-line"><strong>2) Lấy mẫu nghịch đảo CDF (Seed = ${samp.seed}):</strong>
        rút <code>u ~ U(0, 1)</code> → chọn token hạng <code>k</code> thỏa <code>F<sub>k−1</sub> ≤ u &lt; F<sub>k</sub></code>
      </div>
    `;

    // Build visual [0.00 -> 1.00] CDF bar with exact u-pointer
    cdfHost.hidden = false;
    cdfHost.replaceChildren();
    const uVal = Number(samp.u ?? 0);
    const segColors = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ec4899"];
    const barRow = document.createElement("div");
    barRow.className = "cdf-bar-container";

    const barTrack = document.createElement("div");
    barTrack.className = "cdf-track";

    const top5 = step.candidates.slice(0, 5);
    let covered = 0;
    top5.forEach((cand, cIdx) => {
      const wPct = Math.max(0, (cand.cdf_high - cand.cdf_low) * 100);
      covered = cand.cdf_high;
      const seg = document.createElement("div");
      seg.className = `cdf-seg${cand.selected ? " is-selected" : ""}`;
      seg.style.width = `${wPct}%`;
      seg.style.background = cand.selected ? "#4f46e5" : segColors[cIdx % segColors.length];
      seg.style.opacity = cand.selected ? "1" : "0.42";
      seg.title = `#${cand.rank} ${JSON.stringify(cand.text)} · p=${(cand.prob * 100).toFixed(1)}% · CDF [${cand.cdf_low.toFixed(3)}, ${cand.cdf_high.toFixed(3)})`;
      if (wPct >= 10) {
        seg.textContent = formatToken(cand.text);
      }
      barTrack.append(seg);
    });

    const remPct = Math.max(0, (1 - covered) * 100);
    if (remPct > 0.2) {
      const rem = document.createElement("div");
      rem.className = `cdf-seg cdf-seg-other${samp.chosen_rank > 5 ? " is-selected" : ""}`;
      rem.style.width = `${remPct}%`;
      rem.title = `Các token còn lại trong Top-${samp.top_k}: ${(remPct).toFixed(1)}%`;
      if (remPct >= 14) rem.textContent = "Khác";
      barTrack.append(rem);
    }

    // Exact u marker pin
    const pin = document.createElement("div");
    pin.className = "cdf-u-pin";
    pin.style.left = `${Math.max(0, Math.min(100, uVal * 100))}%`;
    pin.innerHTML = `<span class="cdf-u-tag">u = ${uVal.toFixed(4)}</span><i class="cdf-u-line"></i>`;
    barRow.append(barTrack, pin);

    const axis = document.createElement("div");
    axis.className = "cdf-axis";
    axis.innerHTML = `<span>0.00</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00</span>`;
    cdfHost.append(barRow, axis);
  }

  const candHost = $("candidateList");
  candHost.replaceChildren();
  const hdr = document.createElement("div");
  hdr.className = "cand-header";
  hdr.innerHTML = `<span># · Token</span><span>Logit z<sub>i</sub></span><span>Phân phối p<sub>i</sub></span><span>Khoảng CDF</span>`;
  candHost.append(hdr);

  step.candidates.forEach((cand) => {
    const row = document.createElement("div");
    row.className = `cand-row${cand.selected ? " is-selected" : ""}`;

    const tok = document.createElement("span");
    tok.className = "cand-tok";
    tok.textContent = `#${cand.rank} ${formatToken(cand.text)}`;
    tok.title = `Hạng #${cand.rank} · Token #${cand.id}: ${JSON.stringify(cand.text)}`;

    const logitEl = document.createElement("span");
    logitEl.className = "cand-logit";
    logitEl.textContent = Number.isFinite(cand.logit) ? cand.logit.toFixed(2) : "—";

    const barCell = document.createElement("div");
    barCell.className = "cand-bar-cell";
    const bg = document.createElement("div");
    bg.className = "cand-bar-bg";
    const fill = document.createElement("div");
    fill.className = "cand-bar-fill";
    fill.style.width = `${Math.max(2, Math.min(100, cand.prob * 100))}%`;
    bg.append(fill);
    const pct = document.createElement("span");
    pct.className = "cand-prob";
    pct.textContent = `${(cand.prob * 100).toFixed(1)}%${cand.selected ? " ✓" : ""}`;
    barCell.append(bg, pct);

    const cdfCell = document.createElement("span");
    cdfCell.className = "cand-cdf";
    cdfCell.textContent = `[${Number(cand.cdf_low).toFixed(3)}, ${Number(cand.cdf_high).toFixed(3)})`;

    row.append(tok, logitEl, barCell, cdfCell);
    candHost.append(row);
  });

  if (samp.mode === "greedy") {
    $("chosenSummary").innerHTML = `<strong>Lý do chọn:</strong> Chế độ <strong>Greedy</strong> → chọn token có logit lớn nhất <strong>${formatToken(step.text)}</strong> (<code>z = ${samp.chosen_logit}</code>, <code>p = ${(step.prob * 100).toFixed(1)}%</code>).`;
  } else {
    $("chosenSummary").innerHTML = `<strong>Lý do chọn:</strong> Với <code>Seed = ${samp.seed}</code>, rút được <code>u = ${Number(samp.u).toFixed(4)}</code> rơi đúng vào khoảng <code>[${Number(samp.cdf_low).toFixed(4)}, ${Number(samp.cdf_high).toFixed(4)})</code> → chọn <strong>${formatToken(step.text)}</strong> (hạng <strong>#${samp.chosen_rank}</strong>, <code>z = ${samp.chosen_logit}</code>, <code>z/T = ${samp.chosen_scaled_logit}</code>, <code>p = ${(step.prob * 100).toFixed(1)}%</code>).`;
  }

  // Stage 4: MTP Lookahead
  const mtpHost = $("mtpPanel");
  mtpHost.replaceChildren();
  if (step.mtp_lookahead && step.mtp_lookahead.length) {
    $("mtpPill").textContent = `MTP Depth ${data.mtp_depth} đang bật`;

    // Column 0: Depth 0 (NTP chosen token)
    const col0 = document.createElement("div");
    col0.className = "mtp-col is-main";
    col0.innerHTML = `
      <div class="mtp-col-head"><span>Depth 0 (t+1 · đã chọn)</span></div>
      <div class="mtp-item"><span>${formatToken(step.text)}</span><strong>${(step.prob * 100).toFixed(1)}%</strong></div>
    `;
    mtpHost.append(col0);

    // Depth 1 & Depth 2
    step.mtp_lookahead.forEach((dItem) => {
      const col = document.createElement("div");
      col.className = "mtp-col";
      const futureStep = data.steps[idx + dItem.depth];
      const top1Matches = futureStep && dItem.candidates[0] && dItem.candidates[0].id === futureStep.token_id;

      const head = document.createElement("div");
      head.className = "mtp-col-head";
      head.innerHTML = `<span>Depth ${dItem.depth} (đoán t+${dItem.depth + 1})</span>${top1Matches ? '<span class="mtp-match">✓ Khớp bước sau!</span>' : ""}`;
      col.append(head);

      dItem.candidates.forEach((c) => {
        const line = document.createElement("div");
        line.className = "mtp-item";
        line.innerHTML = `<span>${formatToken(c.text)}</span><strong>${(c.prob * 100).toFixed(1)}%</strong>`;
        col.append(line);
      });
      mtpHost.append(col);
    });
  } else {
    $("mtpPill").textContent = "NTP (Depth 0)";
    const note = document.createElement("div");
    note.className = "mtp-disabled";
    note.textContent = "Model này thuộc nhánh NTP (chỉ dự đoán 1 token kế tiếp t+1). Hãy chọn EXP-03 hoặc EXP-04 để xem dự đoán nhìn trước MTP (Depth 1 & Depth 2).";
    mtpHost.append(note);
  }
}

async function runTrace(overrideModelId = null) {
  if (overrideModelId) {
    state.selectedModel = overrideModelId;
    renderModelCards();
  }
  const opts = getOptions();
  if (!opts.prompt.trim()) {
    showError("Hãy nhập prompt trước khi chạy.");
    $("promptInput").focus();
    return;
  }

  stopPlayback();
  showError("");
  setRunning("trace");
  try {
    const data = await postJson("/api/trace", {
      model_id: state.selectedModel,
      ...opts
    });
    if (!data.steps || !data.steps.length) {
      throw new Error("Model dừng ngay ở token <eos> và không sinh thêm token.");
    }
    state.traceData = data;
    $("emptyState").hidden = true;
    $("compareView").hidden = true;
    $("traceView").hidden = false;
    renderTraceStep(0);
  } catch (err) {
    showError(err.message || "Không thể chạy trực quan hóa sinh token.");
  } finally {
    setRunning(null);
  }
}

async function runCompare() {
  const opts = getOptions();
  if (!opts.prompt.trim()) {
    showError("Hãy nhập prompt trước khi so sánh 4 model.");
    $("promptInput").focus();
    return;
  }

  stopPlayback();
  showError("");
  setRunning("compare");
  try {
    const data = await postJson("/api/compare", opts);
    $("compareMeta").textContent = `Tổng ${data.total_seconds.toFixed(2)}s · Top-K=${opts.top_k}`;
    $("comparePromptBox").innerHTML = `<strong>Prompt:</strong> ${opts.prompt}`;

    const grid = $("compareGrid");
    grid.replaceChildren();
    data.results.forEach((item) => {
      const meta = MODEL_META[item.model_id] || { short: item.model_id, bal: "", isFree: false, mtp: "", hasMtp: false };
      const card = document.createElement("article");
      card.className = "compare-card";
      card.innerHTML = `
        <div class="compare-card-head">
          <div>
            <div class="compare-card-title">${meta.short} · ${meta.bal} · ${meta.mtp}</div>
          </div>
          <button class="btn btn-ghost" type="button" data-trace-model="${item.model_id}">◎ Xem từng bước</button>
        </div>
        <div class="compare-metrics">
          <span><strong>${item.generated_tokens}</strong> token</span>
          <span><strong>${item.elapsed_seconds.toFixed(2)}s</strong></span>
          <span><strong>${item.tokens_per_second.toFixed(1)}</strong> tok/s</span>
          <span>Test PPL: <strong>${Number.isFinite(item.test_ppl) ? item.test_ppl.toFixed(2) : "—"}</strong></span>
        </div>
        <div class="compare-story">
          <span class="story-prompt">${opts.prompt}</span><span class="gen-part">${item.text || " (dừng ở EOS)"}</span>
        </div>
      `;
      card.querySelector("[data-trace-model]").addEventListener("click", () => {
        runTrace(item.model_id);
      });
      grid.append(card);
    });

    $("emptyState").hidden = true;
    $("traceView").hidden = true;
    $("compareView").hidden = false;
  } catch (err) {
    showError(err.message || "Không thể so sánh 4 model.");
  } finally {
    setRunning(null);
  }
}

async function init() {
  const status = $("apiStatus");
  try {
    const [hRes, mRes] = await Promise.all([fetch("/api/health"), fetch("/api/models")]);
    if (!hRes.ok || !mRes.ok) throw new Error("Không kết nối được backend.");
    const health = await hRes.json();
    const modelsPayload = await mRes.json();
    state.catalog = modelsPayload.models || [];
    const avail = state.catalog.filter((m) => m.available);
    if (!avail.some((m) => m.id === state.selectedModel) && avail.length) {
      state.selectedModel = avail[0].id;
    }
    renderModelCards();
    status.className = "status-pill ready";
    status.innerHTML = `<i></i>${health.device === "cuda" ? "GPU" : "CPU"} local · ${avail.length}/4 checkpoint sẵn sàng`;
  } catch (err) {
    status.className = "status-pill offline";
    status.innerHTML = "<i></i>Chưa kết nối API";
    showError("Hãy khởi chạy server bằng: python scripts/serve_dashboard.py");
  }

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("promptInput").value = btn.dataset.prompt || "";
      $("promptInput").focus();
      showError("");
    });
  });
  $("traceBtn").addEventListener("click", () => runTrace());
  $("compareBtn").addEventListener("click", runCompare);
  $("prevStepBtn").addEventListener("click", () => {
    stopPlayback();
    renderTraceStep(state.stepIndex - 1);
  });
  $("nextStepBtn").addEventListener("click", () => {
    stopPlayback();
    renderTraceStep(state.stepIndex + 1);
  });
  $("playBtn").addEventListener("click", () => {
    if (state.timer) {
      stopPlayback();
      return;
    }
    if (!state.traceData || !state.traceData.steps.length) return;
    if (state.stepIndex >= state.traceData.steps.length - 1) renderTraceStep(0);
    $("playBtn").textContent = "❚❚ Dừng";
    state.timer = setInterval(() => {
      if (state.stepIndex >= state.traceData.steps.length - 1) {
        stopPlayback();
        return;
      }
      renderTraceStep(state.stepIndex + 1);
    }, 900);
  });
}

init();
