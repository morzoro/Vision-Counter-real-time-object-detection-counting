// Dashboard: polls /api/stats every second, redraws tiles, table, event log and chart.
// No external libraries, so it also works on offline / air-gapped networks.

const COLORS = ["#4ea1ff", "#3ccf7a", "#f5c518", "#e46fd0", "#ff8a4c", "#5ad8d8"];
const colorMap = {};
const colorFor = (label) => colorMap[label] ??= COLORS[Object.keys(colorMap).length % COLORS.length];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString();
const fmtUptime = (s) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + "h " : "") + (h || m ? m + "m " : "") + sec + "s";
};

function renderStats(s) {
  $("status").textContent = s.status;
  $("statusDot").className = "dot " + s.status;
  $("fps").textContent = s.fps.toFixed(1);
  $("countConf").textContent = Math.round(s.count_conf * 100) + " %";
  $("minFrames").textContent = s.min_frames;
  $("pending").textContent = s.pending;
  $("uptime").textContent = fmtUptime(s.uptime_s);
  $("source").textContent = "source: " + s.source;

  const err = $("error");
  err.classList.toggle("hidden", !s.error);
  err.textContent = s.error ? "Error: " + s.error : "";

  // tiles: every class we have seen so far (peak keeps classes that left the frame)
  const labels = [...new Set([...Object.keys(s.peak), ...Object.keys(s.current), ...Object.keys(s.totals)])].sort();
  $("currentTiles").innerHTML = labels.length
    ? labels.map((l) => `
        <div class="tile" style="--c:${colorFor(l)}">
          <div class="label">${esc(l)}</div>
          <div class="value">${s.current[l] ?? 0}</div>
          <div class="sub">peak ${s.peak[l] ?? 0}</div>
        </div>`).join("")
    : `<div class="empty">Nothing detected yet</div>`;

  $("lineCard").style.display = s.line_enabled ? "" : "none";
  const tl = Object.keys(s.totals).sort();
  $("totalsBody").innerHTML = tl.length
    ? tl.map((l) => {
        const t = s.totals[l];
        return `<tr><td><span class="swatch" style="--c:${colorFor(l)}"></span>${esc(l)}</td>
                <td>${t.in}</td><td>${t.out}</td><td>${t.in - t.out}</td></tr>`;
      }).join("")
    : `<tr><td colspan="4" class="empty">No crossings yet</td></tr>`;

  $("events").innerHTML = s.events.length
    ? s.events.map((e) => `
        <li><span>${fmtTime(e.t)} · ${esc(e.label)} #${e.id}</span>
            <span class="dir-${e.dir}">${e.dir === "in" ? "↓ in" : "↑ out"}</span></li>`).join("")
    : `<li class="empty">Waiting for objects to cross the line…</li>`;
}

// ---- tiny line chart on <canvas> ----
function drawChart(history) {
  const canvas = $("chart");
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 34, r: 10, t: 10, b: 22 };
  const pts = history.slice(-300); // last ~5 minutes at 1 sample/s
  const labels = [...new Set(pts.flatMap((p) => Object.keys(p.current)))].sort();
  labels.forEach(colorFor);
  $("legend").innerHTML = labels.map((l) => `<span><span class="swatch" style="--c:${colorFor(l)}"></span>${esc(l)}</span>`).join("");

  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#8a94a3";
  if (pts.length < 2) {
    ctx.fillText("Collecting data…", pad.l, H / 2);
    return;
  }

  const t0 = pts[0].t, t1 = pts[pts.length - 1].t;
  const maxY = Math.max(1, ...pts.flatMap((p) => Object.values(p.current)));
  const step = Math.max(1, Math.ceil((maxY * 1.15) / 4)); // integer grid step, max 4 grid lines
  const steps = Math.ceil((maxY * 1.15) / step);
  const niceMax = step * steps;
  const x = (t) => pad.l + ((t - t0) / Math.max(t1 - t0, 1)) * (W - pad.l - pad.r);
  const y = (v) => H - pad.b - (v / niceMax) * (H - pad.t - pad.b);

  // grid + y labels
  ctx.strokeStyle = "#262c35"; ctx.lineWidth = 1;
  for (let i = 0; i <= steps; i++) {
    const v = step * i;
    ctx.beginPath(); ctx.moveTo(pad.l, y(v)); ctx.lineTo(W - pad.r, y(v)); ctx.stroke();
    ctx.fillText(String(v), 6, y(v) + 4);
  }
  // x labels: start / end
  ctx.fillText(fmtTime(t0), pad.l, H - 6);
  const endLbl = fmtTime(t1);
  ctx.fillText(endLbl, W - pad.r - ctx.measureText(endLbl).width, H - 6);

  ctx.lineWidth = 2; ctx.lineJoin = "round";
  for (const l of labels) {
    ctx.strokeStyle = colorFor(l);
    ctx.beginPath();
    pts.forEach((p, i) => {
      const px = x(p.t), py = y(p.current[l] ?? 0);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.stroke();
  }
}

async function tick() {
  try {
    const [s, h] = await Promise.all([fetch("/api/stats").then((r) => r.json()), fetch("/api/history").then((r) => r.json())]);
    renderStats(s);
    drawChart(h);
  } catch (e) {
    $("status").textContent = "server offline";
    $("statusDot").className = "dot error";
  }
}

$("resetBtn").addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  tick();
});
window.addEventListener("resize", tick);
tick();
setInterval(tick, 1000);
