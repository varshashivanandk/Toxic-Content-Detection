"use strict";
// Every score, threshold, explanation and metric shown comes from the backend.

const NAMES = {
  toxic: "Toxic", severe_toxic: "Severe toxic", obscene: "Obscene", threat: "Threat",
  insult: "Insult", identity_hate: "Identity hate", implicit_hate: "Implicit hate"
};

const SEVERITY = {
  CLEAN: ["Clean", "green"],
  LOW: ["Low", "amber"],
  MEDIUM: ["Medium", "amber"],
  HIGH: ["High", "red"],
  CRITICAL: ["Critical", "red"]
};

// Inputs to try. They are not predictions.
const EXAMPLES = {
  "Clean": [
    "I really enjoyed watching the cricket match yesterday",
    "Great work on the project, very well done"
  ],
  "Toxic": [
    "This is complete garbage and you should be embarrassed for posting it"
  ],
  "Severe toxicity": [
    "You filthy worthless scum, I despise every single thing about you"
  ],
  "Threats": [
    "Say that again and I will hurt you"
  ],
  "Insults": [
    "You are so stupid, I hope you fail at everything"
  ],
  "Identity hate": [
    "I can't stand people of your religion, you are all the same"
  ],
  "Implicit hate": [
    "People like them should not be allowed in our country",
  ],
  "Difficult or ambiguous": [
    "muslims are good people",
    "I don't like football.",
    "That film was so good it destroyed me"
  ]
};

const SEED_ORDER = [
  "DistilBERT-only",
  "HateBERT-only",
  "DistilBERT+LSTM",
  "DistilBERT+BiLSTM",
  "HateBERT+LSTM",
  "HateBERT+BiLSTM (Proposed Model)"
];

const SEED_METRICS = {
  expl_macro_f1: "Explicit macro-F1",
  expl_micro_f1: "Explicit micro-F1",
  expl_roc_auc: "Explicit ROC-AUC",
  expl_hamming: "Explicit Hamming loss",
  impl_f1: "Implicit F1",
  impl_auc: "Implicit ROC-AUC",
  impl_acc: "Implicit accuracy",
  precision: "Precision",
  recall: "Recall"
};

const GEN_METRICS = {
  f1: "F1-score",
  precision: "Precision",
  recall: "Recall",
  auc: "ROC-AUC",
  acc: "Accuracy"
};

const DATASET_ROLE = {
  "HateXplain": ["held", "Held out from all training"],
  "OLID": ["both", "Held-out 20% split"],
  "Jigsaw-test": ["train", "Overlaps training data"]
};

const ABLATIONS = [
  [
    "HateBERT+BiLSTM (Proposed Model)",
    "Proposed model",
    "HateBERT, BiLSTM, attention pooling, shared projection"
  ],
  [
    "Ablation-A: w/o AttentionPool",
    "A: without attention pooling",
    "Mean pooling replaces attention"
  ],
  [
    "Ablation-B: w/o BiLSTM",
    "B: without BiLSTM",
    "Attention pooling directly over HateBERT"
  ],
  [
    "Ablation-C: w/o SharedProj",
    "C: without shared projection",
    "Each head reads the pooled vector"
  ]
];

const $ = id => document.getElementById(id);
const pct = v => (v * 100).toFixed(2) + "%";
const thr = v => Number((v * 100).toFixed(2)) + "%";
const signed = w => (w > 0 ? "+" : "") + w.toFixed(4);
const num = v => (typeof v === "number" ? v.toFixed(3) : null);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);

  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;

    if (k === "class") {
      node.className = v;
    } else {
      node.setAttribute(k, v);
    }
  }

  node.append(...children.filter(c => c !== null && c !== undefined));
  return node;
}

const show = (id, message) => {
  const n = $(id);

  if (!n) {
    console.warn(`Missing HTML element: #${id}`);
    return;
  }

  if (message !== undefined) {
    n.textContent = message;
  }

  n.hidden = message === "";
};

const stat = (value, caption, tone) =>
  el(
    "div",
    {class: "stat " + (tone || "")},
    el("b", {}, value),
    el("span", {}, caption)
  );

const state = {
  info: null,
  result: null,
  explanation: null
};

let current = null;

// A new run aborts the previous run.
function startRun() {
  if (current) current.controller.abort();

  current = {
    controller: new AbortController()
  };

  return current;
}

const isCurrent = run => run === current;

async function getJSON(url, options) {
  let response;

  try {
    response = await fetch(url, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;

    throw new Error(
      "Can't reach the server. Check that app.py is still running, then try again."
    );
  }

  const data = await response.json().catch(() => null);

  if (!response.ok || !data) {
    throw new Error(
      (data && data.error) ||
      `The server returned error ${response.status}. Check the terminal running app.py.`
    );
  }

  return data;
}

const analyze = (body, signal) =>
  getJSON("/api/analyze", {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(body)
  });


/* =========================================================
   NAVIGATION
========================================================= */

function route() {
  const views = [...document.querySelectorAll("[data-view]")];
  const hash = location.hash.slice(1);

  if (hash === "main") return;

  const name = views.some(v => v.dataset.view === hash)
    ? hash
    : "overview";

  for (const v of views) {
    v.hidden = v.dataset.view !== name;
  }

  for (const a of document.querySelectorAll("nav a")) {
    const current = a.hash === "#" + name;

    if (current) {
      a.setAttribute("aria-current", "page");
      a.parentElement.scrollLeft = a.offsetLeft - 60;
    } else {
      a.removeAttribute("aria-current");
    }
  }

  window.scrollTo(0, 0);
}


/* =========================================================
   TOOLTIPS
========================================================= */

function showTip(target) {
  const tip = $("tooltip");

  tip.textContent = target.dataset.tip;
  tip.hidden = false;

  const r = target.getBoundingClientRect();
  const t = tip.getBoundingClientRect();

  tip.style.left =
    Math.max(8, Math.min(r.left, innerWidth - t.width - 8)) + "px";

  tip.style.top =
    (r.bottom + t.height + 14 < innerHeight
      ? r.bottom + 8
      : r.top - t.height - 8) + "px";
}

const hideTip = () => {
  $("tooltip").hidden = true;
};

for (const type of ["mouseover", "focusin", "click"]) {
  document.addEventListener(type, e => {
    const target = e.target.closest("[data-tip]");

    if (target) {
      showTip(target);
    } else if (type !== "mouseover") {
      hideTip();
    }
  });
}

for (const type of ["mouseout", "focusout"]) {
  document.addEventListener(type, e => {
    if (e.target.closest("[data-tip]")) hideTip();
  });
}

addEventListener("scroll", hideTip, {passive: true});

addEventListener("keydown", e => {
  if (e.key === "Escape") hideTip();
});


/* =========================================================
   ANALYSIS
========================================================= */

function setStatus(message = "") {
  show("progress", message);
}

function updateCounter() {
  $("counter").textContent =
    `${$("text").value.length} / 1000 characters`;

  $("stale").hidden =
    !state.result ||
    $("text").value.trim() === state.result.text;
}

function scoreRow(key, data) {
  const p = data.probs[key];
  const t = data.thresholds[key];
  const over = data.flagged.includes(key);

  const source =
    state.info && state.info.threshold_source[key];

  const fill = el("div", {class: "fill"});
  const marker = el("div", {class: "marker"});

  marker.style.left = t * 100 + "%";

  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      fill.style.width = p * 100 + "%";
    })
  );

  return el(
    "li",
    {class: over ? "over" : ""},

    el(
      "div",
      {class: "row"},
      el("span", {class: "name"}, NAMES[key]),
      el("span", {class: "pct"}, pct(p)),
      el(
        "span",
        {class: "chip"},
        over ? "Flagged" : "Not flagged"
      )
    ),

    el(
      "div",
      {class: "track", "aria-hidden": "true"},
      fill,
      marker
    ),

    el(
      "div",
      {class: "thr"},
      `Threshold ${thr(t)}${source ? ", " + source : ""}`
    )
  );
}


function renderResults() {
  const {text, data} = state.result;

  const explicit =
    data.order.filter(k => k !== "implicit_hate");

  const top = explicit.reduce((a, b) =>
    data.probs[b] > data.probs[a] ? b : a
  );

  const count =
    explicit.filter(k => data.flagged.includes(k)).length;

  const implicit =
    data.flagged.includes("implicit_hate");

  const [severity, tone] =
    SEVERITY[data.severity] || [data.severity, "amber"];

  $("analyzedText").textContent = text;

  $("summary").replaceChildren(
    stat(
      data.is_toxic ? "Toxic" : "Clean",
      "Overall status: any output at or above threshold",
      data.is_toxic ? "red" : "green"
    ),

    stat(
      severity,
      "Severity",
      tone
    ),

    stat(
      pct(data.probs[top]),
      `Highest single explicit label (${NAMES[top]}). Not an overall score.`
    ),

    stat(
      implicit ? "Detected" : "Not detected",
      "Implicit hate",
      implicit ? "red" : "green"
    ),

    stat(
      `${count} of ${explicit.length}`,
      "Explicit labels flagged",
      count ? "red" : "green"
    )
  );

  $("explicitScores").replaceChildren(
    ...explicit.map(k => scoreRow(k, data))
  );

  $("implicitScores").replaceChildren(
    scoreRow("implicit_hate", data)
  );

  $("implicitFacts").replaceChildren(
    el("dt", {}, "Binary prediction"),
    el("dd", {}, implicit ? "Implicit hate" : "Not implicit hate"),

    el("dt", {}, "Probability"),
    el("dd", {}, pct(data.probs.implicit_hate)),

    el("dt", {}, "Threshold"),
    el("dd", {}, thr(data.thresholds.implicit_hate))
  );

  const atLimit = explicit.filter(k =>
    data.thresholds[k] >= 0.95 &&
    state.info?.threshold_source[k] === "calibrated"
  );

  show(
    "thresholdNote",
    atLimit.length
      ? `${atLimit.map(k => NAMES[k]).join(" and ")}: the calibrated threshold is at 95%, the highest value the notebook's calibration searches.`
      : ""
  );

  $("results").hidden = false;
  $("emptyResults").hidden = true;
  updateCounter();
}


function clearExplanation() {
  state.explanation = null;

  $("explanation").hidden = true;
  $("explainReady").hidden = true;
  $("explainEmpty").hidden = false;

  show("explainError", "");
}


/* =========================================================
   LIME EXPLANATIONS
========================================================= */

async function explainFor(run, text) {
  const waiting =
    `Generating explanations for all seven outputs with one shared LIME perturbation set (${state.info?.lime.num_samples ?? "many"} samples). Classification scores are already shown below.`;

  $("explainEmpty").hidden = true;

  show("explainProgress", waiting);
  setStatus(waiting);

  try {
    const data = await analyze(
      {text, explain: true},
      run.controller.signal
    );

    if (!isCurrent(run) || data.cancelled) return;

    if (data.lime_error) {
      throw new Error(data.lime_error);
    }

    state.explanation = {
      text,
      data
    };

    renderExplanation();

    $("explainReady").hidden = false;

  } catch (error) {
    if (
      error.name === "AbortError" ||
      !isCurrent(run)
    ) return;

    show("explainError", error.message);
    $("explainEmpty").hidden = false;

  } finally {
    if (isCurrent(run)) {
      show("explainProgress", "");
      setStatus("");
    }
  }
}


async function submit() {
  const text = $("text").value.trim();

  show("formError", "");

  if (!text) {
    show("formError", "Enter a comment first.");
    $("text").focus();
    return;
  }

  const run = startRun();

  clearExplanation();

  state.result = null;

  $("results").hidden = true;
  $("emptyResults").hidden = false;

  show("explainProgress", "");

  setStatus("Running the model");

  try {
    const data = await analyze(
      {text, explain: false},
      run.controller.signal
    );

    if (!isCurrent(run) || data.cancelled) return;

    state.result = {
      text,
      data
    };

    renderResults();

  } catch (error) {
    if (
      error.name === "AbortError" ||
      !isCurrent(run)
    ) return;

    show("formError", error.message);

    $("explainFor").textContent =
      "Analyze a comment first.";

    setStatus("");
    return;
  }

  await explainFor(run, text);
}


/*
 * Renders the explanation for ONE label.
 * This function is called seven times, once for each output.
 */
function renderOneLabelExplanation(
  label,
  items,
  data,
  text,
  isPrimary
) {
  const probability = data.probs[label];
  const threshold = data.thresholds[label];

  const flagged =
    data.flagged.includes(label);

  const sorted = [...(items || [])].sort(
    (a, b) => Math.abs(b.weight) - Math.abs(a.weight)
  );

  const max = Math.max(
    ...sorted.map(i => Math.abs(i.weight)),
    1e-9
  );

  const weights = new Map(
    sorted.map(i => [i.word, i.weight])
  );

  const summary = el(
    "summary",
    {},

    el(
      "span",
      {class: "lime-label-name"},
      NAMES[label]
    ),

    el(
      "span",
      {class: "lime-label-score"},
      pct(probability)
    ),

    el(
      "span",
      {class: "chip " + (flagged ? "lime-flagged" : "")},
      flagged ? "Flagged" : "Not flagged"
    )
  );

  const detail = el(
    "details",
    {class: "lime-label"}
  );

  detail.append(summary);

  // Automatically expand the most relevant label.
  detail.open = Boolean(isPrimary);

  const meta = el(
    "p",
    {class: "muted small"},
    `Threshold ${thr(threshold)} · ${data.lime_samples} shared perturbation samples · ${sorted.length} features`
  );

  const legend = el(
    "div",
    {class: "legend"},

    el(
      "span",
      {},
      `Raises ${NAMES[label]} score`
    ),

    el(
      "span",
      {},
      `Lowers ${NAMES[label]} score`
    )
  );

  /*
   * Highlight the words that influence this particular label.
   */
  const marked = el(
    "blockquote",
    {class: "marked"}
  );

  for (
    const part of text.split(/([\p{L}\p{M}\p{N}_]+)/u)
  ) {
    const weight = weights.get(part);

    if (
      weight === undefined ||
      Math.abs(weight) < 0.1 * max
    ) {
      marked.append(
        document.createTextNode(part)
      );
      continue;
    }

    const mark = el(
      "mark",
      {
        class: weight > 0 ? "toward" : "against",
        tabindex: "0",
        "data-tip": `${part}: ${signed(weight)}`
      },
      part
    );

    const alpha =
      (0.14 + 0.4 * Math.abs(weight) / max).toFixed(2);

    mark.style.backgroundColor =
      weight > 0
        ? `rgba(255,107,125,${alpha})`
        : `rgba(90,169,255,${alpha})`;

    marked.append(mark);
  }

  /*
   * Positive and negative contribution chart.
   */
  const chart = el(
    "div",
    {class: "contrib"}
  );

  for (const item of sorted) {
    const bar = el(
      "i",
      {class: item.weight < 0 ? "neg" : ""}
    );

    bar.style.width =
      50 * Math.abs(item.weight) / max + "%";

    chart.append(
      el("span", {}, item.word),

      el(
        "div",
        {
          class: "axis0",
          "data-tip": `${item.word}: ${signed(item.weight)}`
        },
        bar
      )
    );
  }

  /*
   * Feature-weight table.
   */
  const table = el("table");

  table.append(
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", {}, "Word"),
        el("th", {}, "Weight"),
        el("th", {}, "Effect")
      )
    ),

    el(
      "tbody",
      {},

      ...sorted.map(item =>
        el(
          "tr",
          {},

          el("td", {}, item.word),

          el("td", {}, signed(item.weight)),

          el(
            "td",
            {},
            item.weight > 0
              ? "Raises"
              : item.weight < 0
                ? "Lowers"
                : "No effect"
          )
        )
      )
    )
  );

  const textCard = el(
    "div",
    {class: "card lime-inner"},

    el("h4", {}, "Word-level explanation"),

    legend,

    marked
  );

  const chartCard = el(
    "div",
    {class: "card lime-inner"},

    el("h4", {}, "Positive and negative contributions"),

    chart
  );

  const tableCard = el(
    "div",
    {class: "card lime-inner"},

    el("h4", {}, "Feature weights"),

    el(
      "div",
      {class: "scroll"},
      table
    )
  );

  detail.append(
    meta,

    textCard,

    el(
      "div",
      {class: "split even lime-detail-grid"},
      chartCard,
      tableCard
    )
  );

  return detail;
}


/*
 * Renders ALL SEVEN label explanations together.
 *
 * No class dropdown is required.
 * Every label has its own independent explanation.
 * All explanations use the same shared LIME perturbation set.
 */
function renderExplanation() {
  const {text, data} = state.explanation;

  const explanations =
    data.lime_by_label || {};

  const labels =
    data.order || Object.keys(NAMES);

  const flagged =
    data.flagged || [];

  /*
   * Expand the highest-probability flagged label by default.
   * If no label is flagged, expand the highest-probability label.
   */
  const primary = flagged.length
    ? labels
        .filter(label => flagged.includes(label))
        .sort(
          (a, b) => data.probs[b] - data.probs[a]
        )[0]
    : labels.reduce(
        (best, label) =>
          data.probs[label] > data.probs[best]
            ? label
            : best,
        labels[0]
      );

  $("explainTitle").textContent =
    "All seven label explanations";

  $("explainMeta").textContent =
    `${data.lime_samples} shared perturbation samples · One model evaluation per unique perturbed comment · Independent sigmoid outputs`;

  $("originalText").textContent = text;

  $("limeLabels").replaceChildren(
    ...labels.map(label =>
      renderOneLabelExplanation(
        label,
        explanations[label] || [],
        data,
        text,
        label === primary
      )
    )
  );

  $("explanation").hidden = false;
  $("explainEmpty").hidden = true;
}


/* =========================================================
   RESEARCH AND EVALUATION
========================================================= */

const unavailable = message =>
  el("p", {class: "empty"}, message);


function dotPlot(rows, metric) {
  const lows =
    rows.map(r => r.value - (r.std || 0));

  const highs =
    rows.map(r => r.value + (r.std || 0));

  const pad = Math.max(
    (Math.max(...highs) - Math.min(...lows)) * 0.12,
    0.001
  );

  const min =
    Math.max(0, Math.min(...lows) - pad);

  const max =
    Math.min(1, Math.max(...highs) + pad);

  const x = v =>
    ((v - min) / (max - min)) * 100 + "%";

  const out = el(
    "div",
    {
      role: "list",
      "aria-label": metric
    }
  );

  for (const r of rows) {
    const label =
      r.std === undefined
        ? num(r.value)
        : `${num(r.value)} ± ${num(r.std)}`;

    const track = el(
      "div",
      {
        class: "dot-track",
        "data-tip": `${r.label}: ${r.value.toFixed(4)}${r.std === undefined ? "" : " ± " + r.std.toFixed(4)}`
      }
    );

    if (r.std !== undefined) {
      const whisker = el(
        "div",
        {class: "whisker"}
      );

      whisker.style.left =
        x(r.value - r.std);

      whisker.style.width =
        (2 * r.std / (max - min)) * 100 + "%";

      track.append(whisker);
    }

    const dot = el(
      "div",
      {class: "dot"}
    );

    dot.style.left = x(r.value);

    track.append(dot);

    out.append(
      el(
        "div",
        {
          class: "dot-row" +
            (r.proposed ? " proposed" : ""),
          role: "listitem"
        },

        el("span", {}, r.label),

        track,

        el("span", {}, label)
      )
    );
  }

  out.append(
    el(
      "div",
      {
        class: "dot-axis",
        "aria-hidden": "true"
      },

      el(
        "div",
        {},

        el("span", {}, min.toFixed(3)),

        el(
          "span",
          {},
          ((min + max) / 2).toFixed(3)
        ),

        el("span", {}, max.toFixed(3))
      )
    )
  );

  return out;
}


const meanStd = m =>
  (m ? `${num(m.mean)} ± ${num(m.std)}` : null);

const cell = (text, extra) =>
  el(
    "td",
    {class: text === null ? "na" : extra},
    text === null ? "Not saved" : text
  );


function renderSeeds(r) {
  if (!r.seeds || !r.seeds.length) {
    $("seedBlock").replaceChildren(
      unavailable(
        "No comparison results. Add seed_results_raw.json to the results folder."
      )
    );

    return;
  }

  const models = [...r.seeds].sort(
    (a, b) =>
      (SEED_ORDER.indexOf(a.model) + 99) % 99 -
      (SEED_ORDER.indexOf(b.model) + 99) % 99
  );

  const pick = $("seedMetric");

  pick.replaceChildren(
    ...Object.entries(SEED_METRICS).map(
      ([k, v]) => el("option", {value: k}, v)
    )
  );

  const draw = () => {
    const key = pick.value;

    const rows = models
      .filter(m => m.metrics[key])
      .map(m => ({
        label: m.model,
        value: m.metrics[key].mean,
        std: m.metrics[key].std,
        proposed: m.model === r.proposed
      }));

    $("seedHint").textContent =
      rows.length
        ? `${key === "expl_hamming" ? "Lower is better. " : ""}Mean ± standard deviation. The axis does not start at zero.`
        : "";

    $("seedChart").replaceChildren(
      rows.length
        ? dotPlot(rows, SEED_METRICS[key])
        : unavailable(
            `${SEED_METRICS[key]} was not saved for this comparison. The cross-dataset table under Evaluation includes it.`
          )
    );
  };

  pick.onchange = draw;
  draw();

  const keys = Object.keys(SEED_METRICS);

  const best = Object.fromEntries(
    keys.map(k => {
      const vals = models
        .map(m => m.metrics[k]?.mean)
        .filter(v => v !== undefined);

      return [
        k,
        vals.length
          ? (
              k === "expl_hamming"
                ? Math.min
                : Math.max
            )(...vals)
          : null
      ];
    })
  );

  $("seedTable").replaceChildren(
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", {}, "Model"),
        el("th", {}, "Seeds"),
        ...keys.map(k =>
          el("th", {}, SEED_METRICS[k])
        )
      )
    ),

    el(
      "tbody",
      {},

      ...models.map(m =>
        el(
          "tr",
          {
            class:
              m.model === r.proposed
                ? "proposed"
                : ""
          },

          el("th", {}, m.model),

          el("td", {}, String(m.seeds.length)),

          ...keys.map(k =>
            cell(
              meanStd(m.metrics[k]),
              m.metrics[k]?.mean === best[k]
                ? "best"
                : ""
            )
          )
        )
      )
    )
  );

  $("seedTable").after(
    el(
      "p",
      {class: "muted small"},
      "Bold marks the best mean in each column."
    )
  );
}


function renderAblation(r) {
  const results = new Map(
    (r.ablation || []).map(m => [m.model, m])
  );

  const keys = [
    "expl_macro_f1",
    "expl_roc_auc",
    "impl_f1",
    "impl_auc"
  ];

  $("ablationTable").replaceChildren(
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", {}, "Variant"),
        el("th", {}, "What it uses"),
        ...keys.map(k =>
          el("th", {}, SEED_METRICS[k])
        )
      )
    ),

    el(
      "tbody",
      {},

      ...ABLATIONS.map(([id, title, what]) =>
        el(
          "tr",
          {
            class:
              id === r.proposed
                ? "proposed"
                : ""
          },

          el("th", {}, title),

          el("td", {}, what),

          ...keys.map(k =>
            cell(
              meanStd(results.get(id)?.metrics[k])
            )
          )
        )
      )
    )
  );

  const complete =
    ABLATIONS.every(([id]) => results.has(id));

  show(
    "ablationNote",

    complete
      ? ""
      : (
          r.ablation
            ? "Some ablation variants have no saved runs yet."
            : "No ablation results are saved. After running run_ablation_study in the notebook, copy ablation_progress.json into the results folder and reload. The proposed model's scores in the comparison below come from a different training setup, so they are not shown here."
        )
  );
}


function renderGeneralisation(r) {
  if (!r.generalisation) {
    $("genBlock").replaceChildren(
      unavailable(
        "No cross-dataset results. Add generalisation_results.json to the results folder."
      )
    );

    return;
  }

  const sets = Object.entries(r.generalisation);

  const order = m => {
    const i = SEED_ORDER.indexOf(m);
    return i < 0 ? 99 : i;
  };

  const entries = models =>
    Object.entries(models).sort(
      (a, b) => order(a[0]) - order(b[0])
    );

  const pick = $("genMetric");

  pick.replaceChildren(
    ...Object.entries(GEN_METRICS).map(
      ([k, v]) => el("option", {value: k}, v)
    )
  );

  const tag = name => {
    const role = DATASET_ROLE[name];

    return role
      ? el("span", {class: "tag " + role[0]}, role[1])
      : null;
  };

  const draw = () =>
    $("genCharts").replaceChildren(
      ...sets.map(([name, models]) => {
        const rows = entries(models)
          .filter(([, m]) =>
            typeof m[pick.value] === "number"
          )
          .map(([model, m]) => ({
            label: model,
            value: m[pick.value],
            proposed: model === r.proposed
          }));

        return el(
          "div",
          {},

          el("h4", {}, name + " ", tag(name)),

          rows.length
            ? dotPlot(rows, GEN_METRICS[pick.value])
            : unavailable("Not saved.")
        );
      })
    );

  pick.onchange = draw;
  draw();

  const keys = Object.keys(GEN_METRICS);

  const body = el("tbody");

  for (const [name, models] of sets) {
    body.append(
      el(
        "tr",
        {class: "group"},

        el(
          "th",
          {colspan: String(keys.length + 1)},
          name + " ",
          tag(name)
        )
      )
    );

    const best = Object.fromEntries(
      keys.map(k => [
        k,
        Math.max(
          ...Object.values(models).map(m => m[k] ?? -1)
        )
      ])
    );

    for (const [model, m] of entries(models)) {
      body.append(
        el(
          "tr",
          {
            class:
              model === r.proposed
                ? "proposed"
                : ""
          },

          el("th", {}, model),

          ...keys.map(k =>
            cell(
              num(m[k]),
              m[k] === best[k] ? "best" : ""
            )
          )
        )
      );
    }
  }

  $("genTable").replaceChildren(
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", {}, "Model"),
        ...keys.map(k =>
          el("th", {}, GEN_METRICS[k])
        )
      )
    ),

    body
  );

  const s = r.significance;
}


function renderResearch(r) {
  const proposed =
    r.seeds?.find(m => m.model === r.proposed);

  const stats = [];

  const add = (value, caption) =>
    stats.push(stat(value ?? "Unavailable", caption));

  add(
    meanStd(proposed?.metrics.expl_macro_f1),
    "Explicit macro-F1, mean ± std across seeds"
  );

  add(
    meanStd(proposed?.metrics.impl_f1),
    "Implicit F1, mean ± std across seeds"
  );

  add(
    num(r.generalisation?.HateXplain?.[r.proposed]?.f1),
    "F1 on held-out HateXplain"
  );

  add(
    num(r.generalisation?.OLID?.[r.proposed]?.f1),
    "F1 on the held-out OLID split"
  );

  $("overviewStats").replaceChildren(...stats);

  const t = r.test;

  $("testStats").replaceChildren(
    ...(
      t
        ? [
            [t.explicit?.macro_f1, "Explicit macro-F1"],
            [t.explicit?.micro_f1, "Explicit micro-F1"],
            [t.explicit?.roc_auc, "Explicit ROC-AUC"],
            [t.explicit?.hamming, "Explicit Hamming loss"],
            [t.implicit?.f1, "Implicit F1"],
            [t.implicit?.roc_auc, "Implicit ROC-AUC"],
            [t.implicit?.acc, "Implicit accuracy"]
          ].map(([v, c]) =>
            stat(num(v) ?? "Unavailable", c)
          )
        : [
            unavailable(
              "No test results. Add test_results.json to the results folder."
            )
          ]
    )
  );

  renderSeeds(r);
  renderAblation(r);
  renderGeneralisation(r);

  for (const box of document.querySelectorAll("[data-figures]")) {
    box.replaceChildren(
      ...box.dataset.figures.split(" ").map(name => {
        const f = r.figures[name];

        if (!f) {
          return unavailable(
            `Plot unavailable: ${name}.png is not in the results folder.`
          );
        }

        const url =
          "/results/" + encodeURIComponent(f.file);

        return el(
          "figure",
          {},

          el(
            "a",
            {
              href: url,
              target: "_blank",
              rel: "noopener",
              title: "Open full size"
            },

            el(
              "img",
              {
                src: url,
                alt: f.caption,
                loading: "lazy"
              }
            )
          ),

          el("figcaption", {}, f.caption)
        );
      })
    );
  }

  const errors = Object.values(r.errors || {});

  if (errors.length) {
    show("loadError", errors.join(" "));
  }
}


/* =========================================================
   START
========================================================= */

// Populate example comments.
for (const [category, comments] of Object.entries(EXAMPLES)) {
  $("examples").append(
    el("h4", {}, category),

    ...comments.map(c => {
      const b = el(
        "button",
        {type: "button"},
        c
      );

      b.onclick = () => {
        $("text").value = c;
        updateCounter();
        $("text").focus();
      };

      return b;
    })
  );
}


// Submit analysis form.
$("form").addEventListener("submit", e => {
  e.preventDefault();
  submit();
});


// Clear button.
$("clearBtn").onclick = () => {
  if (current) {
    current.controller.abort();
    current = null;
  }

  setStatus("");

  show("explainProgress", "");

  $("text").value = "";

  state.result = null;

  $("results").hidden = true;
  $("emptyResults").hidden = false;

  $("explainFor").textContent =
    "Analyze a comment first.";

  show("formError", "");

  clearExplanation();

  updateCounter();

  $("text").focus();
};


// Character counter.
$("text").addEventListener(
  "input",
  updateCounter
);


// Ctrl + Enter / Cmd + Enter to submit.
$("text").addEventListener("keydown", e => {
  if (
    e.key === "Enter" &&
    (e.ctrlKey || e.metaKey)
  ) {
    e.preventDefault();
    submit();
  }
});


// Navigation.
addEventListener("hashchange", route);

route();
updateCounter();


// Load backend information.
getJSON("/api/info")
  .then(info => {
    state.info = info;

    $("mockBanner").hidden = !info.mock;

    if (state.result) {
      renderResults();
    }
  })
  .catch(e => {
    show("loadError", e.message);
  });


// Load research results.
getJSON("/api/research")
  .then(renderResearch)
  .catch(e => {
    show(
      "loadError",
      "Research results could not be loaded. " + e.message
    );
  });