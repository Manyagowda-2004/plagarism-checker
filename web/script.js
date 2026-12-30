"use strict";

const $ = (id) => document.getElementById(id);
let data = null;
let version = 0; // changes whenever the inputs change, to drop stale replies

// textContent (never innerHTML) so document text cannot inject markup.
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ name: file.name, data: reader.result.split(",")[1] || "" });
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "";
}

// Banner: particles and the "Start checking" button.
for (let i = 0; i < 18; i += 1) {
  const dot = el("i");
  const size = 3 + Math.random() * 6;
  Object.assign(dot.style, { left: `${Math.random() * 100}%`, width: `${size}px`, height: `${size}px`,
    animationDuration: `${7 + Math.random() * 8}s`, animationDelay: `${-Math.random() * 10}s` });
  $("particles").append(dot);
}
$("start").addEventListener("click", () => {
  $("hero").hidden = true;
  $("app").hidden = false;
  document.body.classList.add("started");
});

// Drag-and-drop zones; clicking them opens the normal file picker.
function showFiles() {
  for (const id of ["original", "suspect"]) {
    const file = $(id).files[0];
    const zone = $(id).parentElement;
    zone.classList.toggle("has-file", Boolean(file));
    zone.querySelector(".hint").textContent = file ? file.name : "Drag & drop here, or click to browse";
  }
  $("run").disabled = !($("original").files[0] && $("suspect").files[0]);
}

for (const zone of document.querySelectorAll(".drop")) {
  const input = zone.querySelector("input");
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (!file) return;
    if (!/\.(docx|pdf|txt)$/i.test(file.name)) return setStatus("Only .docx, .pdf and .txt files are supported.", true);
    const list = new DataTransfer();
    list.items.add(file);
    input.files = list.files;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}
// A file dropped outside a zone should not replace the page.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

function showSettings() {
  for (const input of document.querySelectorAll(".settings input")) {
    input.parentElement.querySelector("output").textContent = input.value;
  }
}
showSettings();
showFiles();

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => {
    for (const other of document.querySelectorAll(".tab")) {
      const active = other === tab;
      other.classList.toggle("active", active);
      other.setAttribute("aria-selected", String(active));
      $(`panel-${other.dataset.tab}`).classList.toggle("active", active);
    }
  });
}

$("form").addEventListener("input", () => {
  version += 1;
  $("results").hidden = true;
  setStatus("");
  showSettings();
  showFiles();
});

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = [$("original").files[0], $("suspect").files[0]];
  if (files.some((f) => f.size > 10 * 1024 * 1024)) {
    return setStatus("Each file must be 10 MB or smaller.", true);
  }
  const started = version;
  const settings = {};
  document.querySelectorAll(".settings input").forEach((i) => { settings[i.name] = Number(i.value); });
  $("run").disabled = true;
  $("results").hidden = true;
  setStatus("");
  $("loader").hidden = false;
  try {
    const [original, suspect] = await Promise.all(files.map(readBase64));
    const response = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ original, suspect, settings }),
    });
    const body = await response.json();
    if (started !== version) return;
    if (!response.ok) throw new Error(body.error);
    data = body;
    render();
    setStatus("Comparison complete.");
  } catch (error) {
    const offline = error instanceof TypeError;
    setStatus(offline ? "Cannot reach the server. Is server.py still running?" : error.message, true);
  } finally {
    $("loader").hidden = true;
    showFiles();
  }
});

function render() {
  const s = data.summary;
  $("metrics").replaceChildren(...[
    ["Suspect sentences matched", `${s.matched_sentence_pct.toFixed(1)}%`],
    ["Suspect words in matches", `${s.matched_word_pct.toFixed(1)}%`],
    ["Original coverage", `${s.original_coverage_pct.toFixed(1)}%`],
    ["Mean best cosine", s.mean_best_cosine.toFixed(3)],
  ].map(([label, value]) => {
    const box = el("div", undefined, "metric");
    box.append(el("b", value), el("span", label));
    return box;
  }));

  $("breakdown").replaceChildren(...data.categories.map((c) => {
    const row = el("label", `${c}: ${s.counts[c]} (${s.percentages[c].toFixed(1)}%)`);
    const bar = el("progress");
    bar.max = 100;
    bar.value = s.percentages[c];
    row.append(bar);
    return row;
  }));

  $("warnings").replaceChildren(...data.warnings.map((w) => el("li", w)));

  $("downloads").replaceChildren(...Object.entries(data.csv).map(([name, text]) => {
    const button = el("button", `Download ${name}`, "btn ghost");
    button.type = "button";
    button.addEventListener("click", () => {
      const link = el("a");
      link.href = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
      link.download = name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
    return button;
  }));

  $("filter").replaceChildren(
    new Option("All matches", "matched"),
    new Option("Every sentence", "all"),
    ...data.categories.map((c) => new Option(c, c)),
  );
  renderMatches();

  $("passages").replaceChildren(...data.passages.map((p) => card(
    `Cosine ${p.cosine.toFixed(3)}`,
    [`Suspect sentences ${p.suspect_range.join(" to ")}`, p.suspect_text],
    [`Original sentences ${p.original_range.join(" to ")}`, p.original_text],
  )));
  if (!data.passages.length) $("passages").append(el("p", "No passages reached the passage threshold."));
  $("results").hidden = false;
}

function card(title, left, right, caution) {
  const box = el("article", undefined, "match");
  const columns = el("div", undefined, "two");
  for (const [heading, text] of [left, right]) {
    const column = el("div");
    column.append(el("p", heading, "muted"), el("p", text));
    columns.append(column);
  }
  box.append(el("h3", title), columns);
  if (caution) box.append(el("p", `Check meaning carefully: ${caution}.`, "caution"));
  return box;
}

function renderMatches() {
  const choice = $("filter").value;
  const unmatched = data.categories[data.categories.length - 1];
  const query = $("search").value.trim().toLowerCase();
  const shown = data.matches.filter((m) =>
    (choice === "all" || (choice === "matched" ? m.category !== unmatched : m.category === choice))
    && `${m.suspect.text} ${m.original.text}`.toLowerCase().includes(query));
  if ($("sort").value === "score") shown.sort((a, b) => b.cosine - a.cosine);
  $("matches").replaceChildren(...shown.map((m) => card(
    `${m.category} · cosine ${m.cosine.toFixed(3)} · word overlap ${Math.round(m.overlap * 100)}%`,
    [`Suspect: sentence ${m.suspect.number}, paragraph ${m.suspect.paragraph}`, m.suspect.text],
    [`${m.category === unmatched ? "Closest original (below threshold)" : "Original"}: sentence ${m.original.number}, paragraph ${m.original.paragraph}`, m.original.text],
    m.caution,
  )));
  if (!shown.length) $("matches").append(el("p", "No sentences in this selection."));
}

// Filtering is outside the form, so it does not clear the results.
$("filter").addEventListener("change", renderMatches);
$("sort").addEventListener("change", renderMatches);
$("search").addEventListener("input", renderMatches);
