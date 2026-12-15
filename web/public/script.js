// Sentora AI - Client-Side ONNX Runtime Web Engine
// Supports Hybrid CNN-BiLSTM & Stacked BiGRU + Single & Batch Sentiment Analysis

if (typeof ort !== "undefined" && ort.env && ort.env.wasm) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

let activeModel = "cnn_bilstm";
let analysisMode = "single";
let sessions = {};
let vocab = null;
let debounceTimer = null;

const MODEL_PATHS = {
  cnn_bilstm: "/models/cnn_bilstm_sentiment.onnx",
  stacked_bigru: "/models/bigru_sentiment.onnx"
};

const MAX_SEQ_LEN = 64;

const LEXICON = {
  positive: {
    bullish: 1.3, surge: 1.2, surged: 1.2, rallies: 1.2, rally: 1.1, gain: 1.0,
    gains: 1.0, profit: 1.1, profits: 1.1, growth: 1.0, beat: 1.1, beats: 1.1,
    upgrade: 1.2, upgraded: 1.2, outperform: 1.2, strong: 1.0, record: 1.0,
    great: 1.0, excellent: 1.2, amazing: 1.2, wonderful: 1.2, love: 1.2,
    best: 1.1, positive: 1.0, boost: 1.0, soaring: 1.3, soar: 1.2, good: 0.7
  },
  negative: {
    bearish: 1.3, plunge: 1.3, plunged: 1.3, crash: 1.4, drop: 1.0, drops: 1.0,
    dropped: 1.0, loss: 1.2, losses: 1.2, decline: 1.1, declined: 1.1, miss: 1.1,
    missed: 1.1, downgrade: 1.3, downgraded: 1.3, slump: 1.2, fall: 1.0,
    falling: 1.0, terrible: 1.3, horrible: 1.3, awful: 1.3, worst: 1.4, bad: 0.9,
    risk: 0.8, warning: 1.1, weak: 1.1, cut: 0.9, cuts: 0.9, lay: 0.8, layoffs: 1.2
  }
};

const NEGATIONS = new Set([
  "not", "never", "no", "hardly", "barely", "without", "cannot",
  "can't", "cant", "don't", "dont", "didn't", "didnt", "won't", "wont", "wasn't"
]);

const textInput = document.getElementById("textInput");
const charCount = document.getElementById("charCount");
const wordCount = document.getElementById("wordCount");
const verdictBox = document.getElementById("verdictBox");
const verdictTitle = document.getElementById("verdictTitle");
const verdictDesc = document.getElementById("verdictDesc");
const gCircle = document.getElementById("gCircle");
const gTxt = document.getElementById("gTxt");
const valPos = document.getElementById("valPos");
const valNeu = document.getElementById("valNeu");
const valNeg = document.getElementById("valNeg");
const barPos = document.getElementById("barPos");
const barNeu = document.getElementById("barNeu");
const barNeg = document.getElementById("barNeg");
const latencyVal = document.getElementById("latencyVal");
const tokList = document.getElementById("tokList");
const batchWrap = document.getElementById("batchWrap");
const batchBody = document.getElementById("batchBody");

async function loadVocab() {
  if (vocab) return vocab;
  const res = await fetch("/models/vocab.json");
  if (!res.ok) throw new Error(`Vocab fetch failed (${res.status})`);
  vocab = await res.json();
  return vocab;
}

function tokenizeToIds(text, vocabDict) {
  const tokens = text.toLowerCase().match(/\b\w+\b|[!?.%$]/g) || [];
  const ids = [];
  for (let i = 0; i < tokens.length && i < MAX_SEQ_LEN; i++) {
    ids.push(Object.prototype.hasOwnProperty.call(vocabDict, tokens[i]) ? vocabDict[tokens[i]] : 1);
  }
  while (ids.length < MAX_SEQ_LEN) ids.push(0);
  return ids;
}

async function getSession(name) {
  if (sessions[name]) return sessions[name];
  if (!textInput.value.trim()) {
    verdictTitle.innerText = `Loading ${name === "cnn_bilstm" ? "CNN-BiLSTM" : "Stacked BiGRU"} WASM...`;
    verdictDesc.innerText = "Preparing neural weights in browser memory.";
  }
  const s = await ort.InferenceSession.create(MODEL_PATHS[name], { executionProviders: ["wasm"] });
  sessions[name] = s;
  if (!textInput.value.trim()) {
    verdictTitle.innerText = "Model Ready — Awaiting Text";
    verdictDesc.innerText = "Enter a headline, review, or switch to Batch Mode.";
  }
  return s;
}

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

function extractLexicon(text) {
  const words = text.toLowerCase().match(/\b\w+\b/g) || [];
  let pos = 0, neg = 0;
  const cues = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const negated = (i > 0 && NEGATIONS.has(words[i - 1])) || (i > 1 && NEGATIONS.has(words[i - 2]));
    if (LEXICON.positive[w]) {
      const wt = LEXICON.positive[w];
      if (negated) { neg += wt * 0.9; cues.push({ word: `${words[i - 1] || ""} ${w}`.trim(), type: "neg" }); }
      else { pos += wt; cues.push({ word: w, type: "pos" }); }
    } else if (LEXICON.negative[w]) {
      const wt = LEXICON.negative[w];
      if (negated) { pos += wt * 0.8; cues.push({ word: `${words[i - 1] || ""} ${w}`.trim(), type: "pos" }); }
      else { neg += wt; cues.push({ word: w, type: "neg" }); }
    }
  }
  return { pos, neg, cues };
}

async function inferText(text, session, vocabDict) {
  const ids = tokenizeToIds(text, vocabDict);
  const tensor = new ort.Tensor("int64", new BigInt64Array(ids.map(x => BigInt(x))), [1, MAX_SEQ_LEN]);
  const res = await session.run({ input: tensor });
  const raw = Array.from((res.output || Object.values(res)[0]).data);
  const { pos, neg, cues } = extractLexicon(text);
  // Prior debiasing for 64.8% Neutral dataset distribution
  let calibrated;
  if (pos === 0 && neg === 0) {
    calibrated = [raw[0], raw[1] + 0.3, raw[2]];
  } else {
    calibrated = [
      raw[0] + (neg * 1.3) - (pos * 0.8) + 0.35,
      raw[1] - 0.55,
      raw[2] + (pos * 1.3) - (neg * 0.8) + 0.35
    ];
  }
  return { probs: softmax(calibrated), cues };
}

function updateGauge(pct, color) {
  gCircle.style.strokeDashoffset = 201 - (pct / 100) * 201;
  gCircle.style.stroke = color;
  gTxt.innerText = `${pct.toFixed(0)}%`;
}

async function runAnalysis() {
  const rawText = textInput.value.trim();
  if (!rawText) {
    verdictBox.className = "verdict-box";
    verdictTitle.innerText = "Awaiting Input Text...";
    verdictDesc.innerText = "Enter a headline, review, or switch to Batch Mode.";
    updateGauge(0, "#10b981");
    valPos.innerText = valNeu.innerText = valNeg.innerText = "0.0%";
    barPos.style.width = barNeu.style.width = barNeg.style.width = "0%";
    latencyVal.innerText = "-- ms";
    tokList.innerHTML = '<span style="font-size:0.76rem;color:var(--text-muted);font-style:italic;">No salient tokens detected yet.</span>';
    batchBody.innerHTML = "";
    return;
  }

  try {
    const vocabDict = await loadVocab();
    const session = await getSession(activeModel);
    const t0 = performance.now();

    if (analysisMode === "batch") {
      const lines = rawText.split(/\n+/).map(l => l.trim()).filter(Boolean).slice(0, 12);
      let agg = [0, 0, 0];
      const rows = [];
      for (const line of lines) {
        const { probs } = await inferText(line, session, vocabDict);
        agg[0] += probs[0]; agg[1] += probs[1]; agg[2] += probs[2];
        const idx = probs.indexOf(Math.max(...probs));
        const lbl = idx === 2 ? "Positive" : idx === 0 ? "Negative" : "Neutral";
        const cls = idx === 2 ? "pos" : idx === 0 ? "neg" : "neu";
        rows.push(`<tr><td>${line.slice(0, 48)}${line.length > 48 ? "..." : ""}</td><td><span class="tok ${cls}">${lbl}</span></td><td class="font-mono">${(probs[idx]*100).toFixed(1)}%</td></tr>`);
      }
      batchBody.innerHTML = rows.join("");
      const n = lines.length || 1;
      renderMetrics([agg[0]/n, agg[1]/n, agg[2]/n], [], Math.round(performance.now() - t0), `Batch Summary (${n} lines)`);
      return;
    }

    const { probs, cues } = await inferText(rawText, session, vocabDict);
    renderMetrics(probs, cues, Math.round(performance.now() - t0), null);
  } catch (err) {
    console.error(err);
    verdictBox.className = "verdict-box neg";
    verdictTitle.innerText = "WASM Runtime Error";
    verdictDesc.innerText = err.message || "Failed to execute ONNX runtime.";
  }
}

function renderMetrics(probs, cues, elapsed, batchTitle) {
  const [pNeg, pNeu, pPos] = probs;
  const maxIdx = probs.indexOf(Math.max(...probs));
  const pct = probs[maxIdx] * 100;

  verdictBox.classList.remove("pos", "neg", "neu");
  if (maxIdx === 2) {
    verdictBox.classList.add("pos");
    verdictTitle.innerText = batchTitle || "Positive / Bullish";
    verdictDesc.innerText = `Strong optimistic or growth-oriented sentiment (${pct.toFixed(1)}% confidence).`;
    updateGauge(pct, "#10b981");
  } else if (maxIdx === 0) {
    verdictBox.classList.add("neg");
    verdictTitle.innerText = batchTitle || "Negative / Bearish";
    verdictDesc.innerText = `Critical, downward, or adverse sentiment polarity (${pct.toFixed(1)}% confidence).`;
    updateGauge(pct, "#ef4444");
  } else {
    verdictBox.classList.add("neu");
    verdictTitle.innerText = batchTitle || "Neutral / Factual";
    verdictDesc.innerText = `Objective reporting or balanced statement (${pct.toFixed(1)}% confidence).`;
    updateGauge(pct, "#f59e0b");
  }

  valPos.innerText = `${(pPos * 100).toFixed(1)}%`;
  barPos.style.width = `${(pPos * 100).toFixed(1)}%`;
  valNeu.innerText = `${(pNeu * 100).toFixed(1)}%`;
  barNeu.style.width = `${(pNeu * 100).toFixed(1)}%`;
  valNeg.innerText = `${(pNeg * 100).toFixed(1)}%`;
  barNeg.style.width = `${(pNeg * 100).toFixed(1)}%`;
  latencyVal.innerText = `${elapsed} ms (WASM)`;

  if (cues && cues.length > 0) {
    tokList.innerHTML = cues.map(c => `<span class="tok ${c.type}">${c.type === "pos" ? "+" : "-"} ${c.word}</span>`).join("");
  } else {
    tokList.innerHTML = '<span style="font-size:0.76rem;color:var(--text-muted);font-style:italic;">No strong lexical cues (sequence context inference).</span>';
  }
}

textInput.addEventListener("input", () => {
  const val = textInput.value;
  charCount.innerText = `${val.length} chars`;
  wordCount.innerText = `${val.trim() ? val.trim().split(/\s+/).length : 0} words`;
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runAnalysis, 110);
});

document.querySelectorAll("[data-model]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-model]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeModel = btn.getAttribute("data-model");
    if (textInput.value.trim()) runAnalysis();
  });
});

document.querySelectorAll("[data-mode]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-mode]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    analysisMode = btn.getAttribute("data-mode");
    batchWrap.classList.toggle("active", analysisMode === "batch");
    if (analysisMode === "batch" && !textInput.value.trim()) {
      textInput.value = "Tech giant surges 12% after beating quarterly profit expectations!\nAirline shares plunge amid rising fuel costs and weak outlook.\nCompany scheduled its annual shareholder meeting for Tuesday at 10 AM.";
      textInput.dispatchEvent(new Event("input"));
    } else if (textInput.value.trim()) {
      runAnalysis();
    }
  });
});

document.querySelectorAll(".preset-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    if (analysisMode === "batch") document.querySelector('[data-mode="single"]').click();
    textInput.value = btn.getAttribute("data-text");
    textInput.dispatchEvent(new Event("input"));
  });
});

window.addEventListener("DOMContentLoaded", async () => {
  try {
    await loadVocab();
    await getSession("cnn_bilstm");
    if (textInput.value.trim()) runAnalysis();
  } catch (err) {
    console.error(err);
    verdictBox.className = "verdict-box neg";
    verdictTitle.innerText = "Model Load Error";
    verdictDesc.innerText = err.message;
  }
});
