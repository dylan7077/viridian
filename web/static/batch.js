// Collection grading — drop N card photos, grade each (front-only) via /api/grade,
// build a live table + running total value. source="batch" so grades skip the public
// feed + Discord webhook. Grades run one at a time (the server serialises anyway).
(function () {
  const $ = (s) => document.querySelector(s);
  const input = $("#bfile"), drop = $("#bdrop"), tbody = $("#btbody"), table = $("#btable");
  const totals = $("#btotals"), progress = $("#bprogress"), progressText = $("#bprogressText");

  let count = 0, totalGbp = 0, pricedN = 0, gradeSum = 0, gradeN = 0, running = false;

  const gradeClass = (g) => g == null ? "g-none" : g >= 9 ? "g-gem" : g >= 7 ? "g-high" : "g-low";
  const money = (sym, n) => sym + Number(n).toLocaleString(undefined,
    { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function priceOf(value) {
    if (!value?.ok || !Array.isArray(value.values)) return null;
    const available = value.values.filter((row) => Number.isFinite(row.graded ?? row.raw));
    return available.find((row) => row.currency === "GBP") || available[0] || null;
  }

  function updateTotals() {
    totals.hidden = false;
    $("#btValue").textContent = pricedN ? money("£", totalGbp) : "—";
    $("#btCount").textContent = count;
    $("#btAvg").textContent = gradeN ? (gradeSum / gradeN).toFixed(1) : "—";
  }

  async function gradeOne(file, status) {
    const url = URL.createObjectURL(file);
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><img class="bt-thumb" src="${url}" alt="" /></td>
      <td class="bt-name"><span class="bt-muted">Identifying…</span></td>
      <td class="bt-grade"><span class="bt-spin"></span></td>
      <td class="bt-val bt-muted">—</td>`;
    tbody.appendChild(tr);
    table.hidden = false;

    const fd = new FormData();
    fd.append("file", file);
    fd.append("source", "batch");
    let res = null;
    for (let attempt = 0; attempt < 5; attempt++) {
      progressText.textContent = status;
      // fetch() has no default timeout — bound each card so one stalled connection
      // can't hang the whole collection run.
      const ctrl = new AbortController();
      const bail = setTimeout(() => ctrl.abort(), 60000);
      let delay = 0;
      try {
        const r = await fetch("/api/grade", { method: "POST", body: fd, signal: ctrl.signal });
        res = await r.json();
        if (r.status === 503 && res?.busy) delay = 1500;
        if (r.status === 429 && res?.rate_limited) {
          const seconds = Number(r.headers.get("Retry-After"));
          if (seconds > 0 && seconds <= 60) delay = seconds * 1000;
        }
      } catch (e) { res = null; }
      finally { clearTimeout(bail); }
      if (!delay || attempt === 4) break;
      progressText.textContent = `${status} Retrying in ${Math.ceil(delay / 1000)}s.`;
      await new Promise((resolve) => setTimeout(resolve, delay));
    }

    if (!res || !res.ok) {
      tr.querySelector(".bt-name").textContent = res?.message || "Couldn't grade this photo";
      tr.querySelector(".bt-grade").innerHTML = "—";
      return;
    }
    const card = (res.match && res.match.card) || {};
    const grade = res.grade ? res.grade.overall : null;
    const price = priceOf(res.value);
    const name = tr.querySelector(".bt-name");
    if (card.name) {
      const title = document.createElement("b");
      title.textContent = card.name;
      const set = document.createElement("span");
      set.className = "bt-set";
      set.textContent = [card.set, card.number ? `#${card.number}` : ""].filter(Boolean).join(" · ");
      name.replaceChildren(title, set);
    } else {
      name.textContent = "Unidentified card";
    }
    tr.querySelector(".bt-grade").innerHTML = grade != null
      ? `<span class="bt-chip ${gradeClass(grade)}">${grade}</span>` : "—";
    count++;
    if (price) {
      const value = price.graded ?? price.raw;
      const cell = tr.querySelector(".bt-val");
      const label = document.createElement("b");
      label.textContent = money(price.symbol || `${price.currency} `, value);
      cell.replaceChildren(label);
      cell.classList.remove("bt-muted");
      if (price.currency === "GBP") {
        totalGbp += value;
        pricedN++;
      }
    }
    if (grade != null) { gradeSum += grade; gradeN += 1; }
    updateTotals();
  }

  async function handle(files) {
    if (running) return;
    const list = Array.from(files).filter((f) => f.type.startsWith("image/")).slice(0, 24);
    if (!list.length) return;
    running = true;
    drop.classList.add("busy");
    progress.hidden = false;
    try {
      for (let i = 0; i < list.length; i++) {
        await gradeOne(list[i], `Grading ${i + 1} of ${list.length}…`);
      }
    } finally {
      progress.hidden = true;
      drop.classList.remove("busy");
      running = false;
    }
  }

  input.addEventListener("change", (e) => {
    const files = Array.from(e.target.files);
    e.target.value = "";
    return handle(files);
  });
  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => handle(e.dataTransfer.files));
})();
