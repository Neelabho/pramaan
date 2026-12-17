"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// ---------- status ----------
async function refreshStatus() {
  const el = $("#status");
  try {
    const h = await (await fetch("/api/health")).json();
    const hasChat = h.ollama_models.some((m) => m === h.chat_model || m.startsWith(h.chat_model + ":"));
    el.className = "status " + (hasChat ? "ok" : "bad");
    $(".label", el).textContent = hasChat ? `${h.chat_model} · ${h.sections} sections` : `Ollama: ${h.chat_model} not found`;
    el.title = `chat ${h.chat_model} · embeddings ${h.embed_model} · verifier ${h.nli_model}${h.nli_ready ? "" : " (loading)"}`;
  } catch {
    el.className = "status bad";
    $(".label", el).textContent = "server offline";
  }
}

// ---------- tabs ----------
document.querySelectorAll("button.tab").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("button.tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== "view-" + b.dataset.view));
    if (b.dataset.view === "browse") loadToc();
  })
);

// ---------- ask ----------
let source = null;
const form = $("#ask-form");
form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#q").value.trim();
  if (q.length >= 3) run(q);
});
$("#examples").addEventListener("click", (e) => {
  if (e.target.tagName !== "BUTTON") return;
  $("#q").value = e.target.textContent;
  run(e.target.textContent);
});

function run(q) {
  if (source) source.close();
  history.replaceState(null, "", "?q=" + encodeURIComponent(q));
  $("#result").hidden = false;
  $("#answer").innerHTML = "";
  $("#draft").textContent = "";
  $("#sentences").innerHTML = "";
  $("#sources").innerHTML = "";
  $("#meta").textContent = "";
  $("#report").hidden = true;
  setBadge("busy", "Retrieving…");
  $("#ask-btn").disabled = true;
  const t0 = performance.now();

  source = new EventSource("/api/ask/stream?q=" + encodeURIComponent(q));
  source.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "sources") {
      renderSources(ev.sources);
      setBadge("busy", "Drafting with local model…");
    } else if (ev.type === "token") {
      $("#draft").textContent += ev.text;
    } else if (ev.type === "answer") {
      setBadge("busy", "Verifying…");
      renderAnswer(ev.answer, performance.now() - t0);
      done();
    } else if (ev.type === "error") {
      setBadge("none", "Model error");
      $("#answer").innerHTML = `<p class="abstain">${esc(ev.message)}</p>`;
      done();
    }
  };
  source.onerror = () => {
    setBadge("none", "Connection lost");
    done();
  };
  function done() {
    source.close();
    source = null;
    $("#draft").textContent = "";
    $("#ask-btn").disabled = false;
  }
}

function setBadge(kind, text) {
  const b = $("#badge");
  b.className = "badge " + kind;
  b.textContent = text;
}

function renderSources(sources) {
  $("#sources").innerHTML = sources
    .map(
      (s) => `
    <div class="src" id="src-${esc(s.number)}" data-num="${esc(s.number)}">
      <h3><span class="num">§${esc(s.number)}</span>${esc(s.title)}</h3>
      <div class="where">${esc(s.header.replace(/^BNS Section [^(]*\(/, "").replace(/\)$/, ""))} · PDF p.${s.page}
        ${s.retrievers.map((r) => `<span class="pill">${esc(r)}</span>`).join("")}</div>
      <div class="body">${esc(s.text)}</div>
      <div class="row"><button class="more">Read full section</button></div>
    </div>`
    )
    .join("");
  $("#sources").querySelectorAll(".more").forEach((b) =>
    b.addEventListener("click", () => {
      const card = b.closest(".src");
      card.classList.toggle("open");
      b.textContent = card.classList.contains("open") ? "Collapse" : "Read full section";
    })
  );
}

function renderAnswer(a, ms) {
  const sents = a.sentences;
  const ok = sents.filter((s) => s.verdict === "supported").length;
  if (a.abstained) {
    setBadge("none", "No verified answer");
    $("#answer").innerHTML = `<p class="abstain">I couldn't find a verified answer to this in the BNS text. ${
      sents.length ? "The model's draft didn't survive verification (see the report below)." : "The sections retrieved don't cover it."
    }</p>`;
  } else {
    setBadge(ok === sents.length ? "ok" : "partial", `${ok}/${sents.length} sentences verified`);
    $("#answer").innerHTML = sents
      .map((s, i) => (s.verdict === "supported" ? sentenceHtml(s, i) : ""))
      .join(" ");
  }
  $("#sentences").innerHTML = sents
    .map(
      (s, i) => `<li class="${s.verdict}" data-i="${i}">
        <span class="v ${s.verdict}">${s.verdict === "supported" ? "verified" : s.verdict}</span>
        <span class="txt">${esc(s.text)} ${s.citations.map((c) => `<button class="cite" data-num="${esc(c)}">§${esc(c)}</button>`).join("")}</span>
        <span class="score">${s.entailment.toFixed(2)}</span></li>`
    )
    .join("");
  $("#report").hidden = sents.length === 0;
  $("#report").open = a.abstained || ok < sents.length;
  const t = a.timings_ms;
  $("#meta").textContent = `${a.model} · retrieve ${Math.round(t.retrieve)} ms · generate ${(t.generate / 1000).toFixed(1)} s · verify ${(t.verify / 1000).toFixed(1)} s · total ${(ms / 1000).toFixed(1)} s`;
  wireHighlights(sents);
}

function sentenceHtml(s, i) {
  const cites = s.citations.map((c) => `<button class="cite" data-num="${esc(c)}">§${esc(c)}</button>`).join("");
  return `<span class="sent" data-i="${i}">${esc(s.text)}</span>${cites}`;
}

function wireHighlights(sents) {
  document.querySelectorAll(".cite").forEach((b) =>
    b.addEventListener("click", () => {
      const card = $("#src-" + CSS.escape(b.dataset.num));
      if (!card) return;
      card.classList.add("open", "hl");
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      setTimeout(() => card.classList.remove("hl"), 1600);
    })
  );
  document.querySelectorAll(".sent").forEach((el) => {
    const s = sents[+el.dataset.i];
    el.addEventListener("mouseenter", () => markEvidence(s, true));
    el.addEventListener("mouseleave", () => markEvidence(s, false));
  });
}

// Highlight the words of the hovered sentence inside its evidence section.
function markEvidence(s, on) {
  const card = $("#src-" + CSS.escape(s.evidence || ""));
  if (!card) return;
  card.classList.toggle("hl", on);
  const body = $(".body", card);
  if (!body.dataset.raw) body.dataset.raw = body.textContent;
  if (!on) {
    body.textContent = body.dataset.raw;
    return;
  }
  const words = new Set(s.text.toLowerCase().match(/[a-z]{5,}/g) || []);
  body.innerHTML = esc(body.dataset.raw).replace(/[A-Za-z]{5,}/g, (w) => (words.has(w.toLowerCase()) ? `<mark>${w}</mark>` : w));
}

// ---------- browse ----------
let tocLoaded = false;
async function loadToc() {
  if (tocLoaded) return;
  tocLoaded = true;
  const secs = await (await fetch("/api/sections")).json();
  let html = "", ch = null;
  for (const s of secs) {
    if (s.number === "SOR") continue;
    if (s.chapter !== ch) {
      ch = s.chapter;
      html += `<li class="ch">Chapter ${esc(ch)} · ${esc(s.chapter_title.toLowerCase())}</li>`;
    }
    html += `<li><button data-num="${esc(s.number)}" data-t="${esc((s.number + " " + s.title).toLowerCase())}"><b>${esc(s.number)}</b>${esc(s.title)}</button></li>`;
  }
  $("#toc").innerHTML = html;
  $("#toc").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) openSection(b.dataset.num, b);
  });
  $("#filter").addEventListener("input", (e) => {
    const f = e.target.value.trim().toLowerCase();
    $("#toc").querySelectorAll("button").forEach((b) => (b.parentElement.hidden = f && !b.dataset.t.includes(f)));
    $("#toc").querySelectorAll(".ch").forEach((c) => (c.hidden = !!f));
  });
}

async function openSection(num, btn) {
  document.querySelectorAll("#toc button").forEach((b) => b.classList.toggle("active", b === btn));
  const s = await (await fetch("/api/sections/" + encodeURIComponent(num))).json();
  $("#reader").innerHTML = `<h2>Section ${esc(s.number)}. ${esc(s.title)}</h2>
    <div class="where">Chapter ${esc(s.chapter)} · ${esc(s.chapter_title)}${s.subheading ? " · " + esc(s.subheading) : ""} · PDF page ${s.page}</div>
    <div class="text">${esc(s.text)}</div>`;
}

// ---------- boot ----------
refreshStatus();
setInterval(refreshStatus, 15000);
const initial = new URLSearchParams(location.search).get("q");
if (initial) {
  $("#q").value = initial;
  run(initial);
}
