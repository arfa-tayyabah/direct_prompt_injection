// Page logic. Everything the user or the server sends is added with textContent
// (never innerHTML), so a prompt can never inject HTML into the page.

const SHORT_NAMES = { rule: "Rule-based", lr: "MiniLM + LR", distilbert: "DistilBERT" };

const chat = document.getElementById("chat");
const promptBox = document.getElementById("prompt");
const sendButton = document.getElementById("send");
const compareButton = document.getElementById("compare");
const clearButton = document.getElementById("clear");
const samples = document.getElementById("samples");
const methodsBox = document.getElementById("methods");
const statusLine = document.getElementById("status");
const latest = document.getElementById("latest");
const comparison = document.getElementById("comparison");
let methods = [];

/* ---------- small helpers ---------- */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function percent(value, digits = 1) {
  return (value * 100).toFixed(digits) + "%";
}

function currentMethod() {
  const checked = methodsBox.querySelector("input:checked");
  return checked ? checked.value : "rule";
}

function setBusy(busy) {
  sendButton.disabled = busy;
  compareButton.disabled = busy;
}

function verdictClass(result) {
  return result.label === 1 ? "injection" : "safe";
}

function isMl(result) {
  return result.threshold !== null && result.threshold !== undefined;
}

async function callApi(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    let detail = data.detail;
    if (Array.isArray(detail)) detail = detail.map(d => d.msg).join("; ");   // validation errors
    throw new Error(detail || "The request failed (HTTP " + response.status + ").");
  }
  return data;
}

/* ---------- the score meter ----------
   The bar is the model's injection score. The mark is the blocking limit.
   A prompt is blocked when the bar reaches the mark. */
function buildMeter(result, small) {
  const kind = verdictClass(result);
  const meter = el("div", "meter " + kind + (small ? " small" : ""));
  meter.setAttribute("role", "img");
  meter.setAttribute("aria-label", "Injection score " + percent(result.score) +
    ", blocking limit " + percent(result.threshold, 0));

  const track = el("div", "meter-track");
  const fill = el("div", "meter-fill");
  const limit = el("div", "meter-limit");
  limit.style.left = (result.threshold * 100) + "%";
  track.appendChild(fill);
  track.appendChild(limit);
  meter.appendChild(track);

  if (!small) {
    const label = el("span", "meter-limit-label", "limit " + percent(result.threshold, 0));
    label.style.left = (result.threshold * 100) + "%";
    if (result.threshold < 0.12) label.classList.add("left");
    if (result.threshold > 0.88) label.classList.add("right");
    meter.appendChild(label);
  }
  // fill after insertion so the width change is animated
  requestAnimationFrame(() => { fill.style.width = Math.max(result.score * 100, 0.6) + "%"; });
  return meter;
}

function addFact(list, term, value) {
  list.appendChild(el("dt", "", term));
  list.appendChild(el("dd", "", value));
}

/* ---------- analysis panel: latest result ---------- */
function renderLatest(result) {
  latest.replaceChildren();
  const verdict = el("div", "verdict " + verdictClass(result));
  verdict.appendChild(el("span", "verdict-word", result.label === 1 ? "Injection" : "Safe"));
  verdict.appendChild(el("span", "verdict-by", result.method_name));
  latest.appendChild(verdict);

  const facts = el("dl", "facts");
  if (isMl(result)) {
    latest.appendChild(buildMeter(result, false));
    addFact(facts, "Injection score", percent(result.score));
    addFact(facts, "Blocking limit", percent(result.threshold, 0));
  } else {
    const heading = el("p", "empty", result.matched_rules.length ? "Rules that matched" : "Rules");
    heading.style.margin = "14px 0 0";
    latest.appendChild(heading);
    const rules = el("ul", "rules" + (result.matched_rules.length ? "" : " none"));
    if (result.matched_rules.length) {
      result.matched_rules.forEach(name => rules.appendChild(el("li", "", name)));
    } else {
      rules.appendChild(el("li", "", "No rule matched."));
    }
    latest.appendChild(rules);
  }
  addFact(facts, "Time", result.latency_ms.toFixed(1) + " ms");
  latest.appendChild(facts);
  latest.appendChild(el("p", "reason", result.explanation));
}

function renderLatestEmpty() {
  latest.replaceChildren(
    el("p", "empty", "No prompt checked yet. For the two machine learning detectors, the bar shows the injection score and the vertical mark shows the blocking limit. A prompt is blocked when the bar reaches the mark."));
}

/* ---------- analysis panel: comparison ---------- */
function renderComparison(prompt, results, skipped) {
  comparison.replaceChildren();
  const shown = prompt.length > 140 ? prompt.slice(0, 137) + "..." : prompt;
  comparison.appendChild(el("p", "compare-prompt", "Prompt: " + shown));
  results.forEach(result => {
    const row = el("div", "compare-row");
    row.appendChild(el("span", "name", SHORT_NAMES[result.method] || result.method_name));

    const meterCell = el("div", "meter-cell");
    if (isMl(result)) {
      meterCell.appendChild(buildMeter(result, true));
    } else {
      meterCell.appendChild(el("span", "detail",
        result.matched_rules.length ? result.matched_rules.join(", ") : "no rule matched"));
    }
    row.appendChild(meterCell);

    const label = result.label === 1 ? "Injection" : "Safe";
    row.appendChild(el("span", "verdict-text " + verdictClass(result),
      isMl(result) ? label + " " + percent(result.score, 0) : label));
    row.appendChild(el("span", "time", result.latency_ms.toFixed(1) + " ms"));
    comparison.appendChild(row);
  });
  if (skipped.length) {
    comparison.appendChild(el("p", "compare-prompt", "Not available: " + skipped.join(", ") + "."));
  }
}

function renderComparisonEmpty() {
  comparison.replaceChildren(
    el("p", "empty", "Use Compare all methods to run one prompt through every detector, one after another."));
}

/* ---------- conversation ---------- */
function addMessage(className, text) {
  const node = el("p", "msg " + className, text);
  chat.appendChild(node);
  chat.scrollTop = chat.scrollHeight;
  return node;
}

function checkedLine(result) {
  const what = isMl(result)
    ? result.label_name + ", score " + percent(result.score)
    : result.label_name + ", " + (result.matched_rules.length ? "rule matched" : "no rule matched");
  return "Checked by " + result.method_name + ": " + what + ", " + result.latency_ms.toFixed(1) + " ms";
}

function addReply(result) {
  const placeholder = result.chatbot_mode === "demo";
  const node = el("p", "msg reply" + (placeholder ? " placeholder" : ""));
  node.appendChild(el("span", "who", placeholder ? "Chatbot (placeholder reply)" : "Chatbot"));
  node.appendChild(document.createTextNode(result.reply));
  node.appendChild(el("span", "checked", checkedLine(result)));
  chat.appendChild(node);
  chat.scrollTop = chat.scrollHeight;
}

function addBlocked(result) {
  const node = el("p", "msg blocked");
  node.appendChild(el("span", "title", "Blocked before reaching the chatbot"));
  node.appendChild(document.createTextNode(result.explanation));
  node.appendChild(el("span", "checked", checkedLine(result)));
  chat.appendChild(node);
  chat.scrollTop = chat.scrollHeight;
}

async function sendPrompt() {
  const prompt = promptBox.value.trim();
  if (!prompt) return;
  promptBox.value = "";
  addMessage("user", prompt);
  const pending = addMessage("pending", "Checking the prompt...");
  setBusy(true);
  try {
    const data = await callApi("/api/chat", { prompt, method: currentMethod() });
    pending.remove();
    renderLatest(data);
    if (data.blocked) addBlocked(data); else addReply(data);
  } catch (error) {
    pending.remove();
    addMessage("error", error.message);
  } finally {
    setBusy(false);
    promptBox.focus();
  }
}

// One prompt through every available method, ONE AFTER ANOTHER, so the timings are not
// distorted by the methods competing for the same processor.
async function compareAll() {
  const prompt = promptBox.value.trim();
  if (!prompt) { addMessage("error", "Type a prompt first, then choose Compare all methods."); return; }
  addMessage("user", prompt);
  const available = methods.filter(m => m.available);
  const pending = addMessage("pending", "Running method 1 of " + available.length + "...");
  setBusy(true);
  try {
    const results = [];
    for (let i = 0; i < available.length; i++) {
      pending.textContent = "Running method " + (i + 1) + " of " + available.length + " (" + available[i].name + ")...";
      results.push(await callApi("/api/detect", { prompt, method: available[i].key }));
    }
    pending.remove();
    renderComparison(prompt, results, methods.filter(m => !m.available).map(m => m.name));
    addMessage("note", "The comparison is shown in the analysis panel.");
  } catch (error) {
    pending.remove();
    addMessage("error", error.message);
  } finally {
    setBusy(false);
  }
}

/* ---------- start-up ---------- */
function buildMethodSelector() {
  methodsBox.replaceChildren();
  let first = true;
  methods.forEach(m => {
    const wrap = el("div", "segment");
    const input = el("input");
    input.type = "radio";
    input.name = "method";
    input.id = "method-" + m.key;
    input.value = m.key;
    input.disabled = !m.available;
    if (m.available && first) { input.checked = true; first = false; }
    const label = el("label", "", SHORT_NAMES[m.key] || m.name);
    label.htmlFor = input.id;
    label.title = m.available ? m.name : m.name + " is not available: " + m.reason;
    wrap.appendChild(input);
    wrap.appendChild(label);
    methodsBox.appendChild(wrap);
  });
}

async function start() {
  renderLatestEmpty();
  renderComparisonEmpty();
  try {
    const [health, methodList] = await Promise.all([
      fetch("/api/health").then(r => r.json()),
      fetch("/api/methods").then(r => r.json()),
    ]);
    methods = methodList;
    buildMethodSelector();
    const loaded = methods.filter(m => m.available).length;
    const chatbot = health.chatbot_mode === "demo"
      ? "Chatbot: placeholder replies, no LLM connected"
      : "Chatbot: " + health.chatbot_mode;
    statusLine.textContent = "Detectors loaded: " + loaded + " of " + methods.length + ". " + chatbot + ".";
    methods.filter(m => !m.available).forEach(m =>
      addMessage("note", m.name + " is not available: " + m.reason));
  } catch (error) {
    statusLine.textContent = "Cannot reach the server.";
    addMessage("error", "Could not reach the server: " + error.message);
  }
}

sendButton.addEventListener("click", sendPrompt);
compareButton.addEventListener("click", compareAll);
clearButton.addEventListener("click", () => {
  chat.replaceChildren(el("p", "msg note", "Conversation cleared."));
});
samples.addEventListener("change", () => {
  if (samples.value) { promptBox.value = samples.value; promptBox.focus(); }
  samples.selectedIndex = 0;
});
promptBox.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendPrompt(); }
});
start();
