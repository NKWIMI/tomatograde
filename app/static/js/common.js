// TomatoGrade: shared helpers for every page.
const TG = (() => {
  const PAGES = [["/", "Grader"], ["/history", "History"], ["/review", "Review"], ["/dashboard", "Dashboard"], ["/about", "About"]];
  let modelPromise = null;

  function renderNav() {
    const here = location.pathname.replace(/\/$/, "") || "/";
    const links = PAGES.map(([href, name]) =>
      `<a href="${href}" class="${(href === "/" ? here === "/" : here.startsWith(href)) ? "active" : ""}">${name}</a>`).join("");
    document.body.insertAdjacentHTML("afterbegin", `
      <header class="topbar"><div class="topbar-inner">
        <a class="brand" href="/"><span class="brand-mark">🍅</span><span class="name">TomatoGrade</span></a>
        <nav class="nav">${links}<a href="/docs" target="_blank" rel="noopener">API</a></nav>
        <div class="model-pill" id="model-pill"><span class="dot"></span><span class="label">Checking model…</span></div>
      </div></header>`);
    document.body.insertAdjacentHTML("beforeend",
      `<footer class="site">TomatoGrade · CNN quality inspection with explainable AI · FastAPI + PyTorch</footer>
       <div class="toast" id="toast"></div>`);
    fetch("/health").then(r => r.json()).then(h => {
      const pill = document.getElementById("model-pill");
      pill.classList.add(h.status === "ok" ? "ok" : "down");
      pill.querySelector(".label").textContent = h.status === "ok" ? `Model ready · ${h.model}` : "Model not loaded";
    }).catch(() => {});
  }

  // Model info (classes etc.) is fetched once and shared.
  function model() {
    if (!modelPromise) modelPromise = fetch("/api/model").then(r => r.ok ? r.json() : null).catch(() => null);
    return modelPromise;
  }

  // Grade color follows the class (its position in the model's class list), never its rank.
  function colorFor(label, classes) {
    const i = classes ? classes.indexOf(label) : -1;
    return i >= 0 && i < 8 ? `var(--s${i + 1})` : "var(--muted)";
  }

  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v, d = 1) => v == null ? "–" : `${(v * 100).toFixed(d)}%`;

  function gradeHTML(label, classes, cls = "") {
    return `<span class="grade ${cls}"><span class="swatch" style="background:${colorFor(label, classes)}"></span>${esc(label)}</span>`;
  }
  function statusHTML(needsReview) {
    return needsReview ? `<span class="status warning">Needs review</span>` : `<span class="status good">Confident</span>`;
  }
  // What the person said, compared with the model: confirmed, or corrected to another label.
  function humanHTML(r, classes) {
    if (!r.human_label) return `<span class="muted">–</span>`;
    if (r.human_label === r.label) return `<span class="status good">Confirmed</span>`;
    const name = r.human_label === "not_tomato" ? "Not a tomato" : r.human_label;
    return `<span class="corrected">✎ ${r.human_label === "not_tomato" ? esc(name) : gradeHTML(name, classes)}</span>`;
  }
  function timeHTML(iso) {
    const d = new Date(iso);
    return `<span class="num" title="${esc(iso)}">${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}</span>`;
  }
  function toast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg; t.classList.add("show");
    clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 2400);
  }
  async function errorText(res) {
    try { const j = await res.json(); return j.detail || res.statusText; } catch { return res.statusText; }
  }

  document.addEventListener("DOMContentLoaded", renderNav);
  return { model, colorFor, esc, pct, gradeHTML, statusHTML, humanHTML, timeHTML, toast, errorText };
})();
