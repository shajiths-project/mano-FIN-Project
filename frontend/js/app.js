// ══════════════════════════════════════════════════════════
//  HyperAI — Main Application Logic
// ══════════════════════════════════════════════════════════

const $ = id => document.getElementById(id);

// ── Section navigation ─────────────────────────────────────
function showSection(name) {
  document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
  $(`section-${name}`).classList.add("active");
  $(`nav-${name}`).classList.add("active");
  if (name === "metrics") loadMetrics();
}

// ── Health check on load ───────────────────────────────────
async function checkHealth() {
  const dot  = $("statusDot");
  const text = $("statusText");
  dot.className = "status-dot loading";
  text.textContent = "Connecting…";
  try {
    const data = await apiHealth();
    if (data.pipeline_ready) {
      dot.className = "status-dot ready";
      text.textContent = "Pipeline Ready";
    } else {
      dot.className = "status-dot loading";
      text.textContent = "Initialising…";
      setTimeout(checkHealth, 4000);
    }
  } catch {
    dot.className = "status-dot error";
    text.textContent = "Server Offline";
    showToast("⚠️ Cannot reach the backend server. Make sure uvicorn is running on port 8000.", "error");
  }
}

// ── Form submission ────────────────────────────────────────
async function submitPrediction(e) {
  e.preventDefault();
  const form = e.target;
  const fd   = new FormData(form);

  const payload = {
    systolic_bp:       parseFloat(fd.get("systolic_bp")),
    diastolic_bp:      parseFloat(fd.get("diastolic_bp")),
    heart_rate:        parseFloat(fd.get("heart_rate")),
    bmi:               parseFloat(fd.get("bmi")),
    age:               parseInt(fd.get("age")),
    gender:            fd.get("gender"),
    smoking_status:    fd.get("smoking_status"),
  };

  // Optional fields
  const optional = { cholesterol: "float", glucose: "float", physical_activity: "float" };
  for (const [key, type] of Object.entries(optional)) {
    const raw = fd.get(key);
    if (raw && raw.trim() !== "") payload[key] = type === "float" ? parseFloat(raw) : parseInt(raw);
  }
  payload.family_history = fd.get("family_history") === "true";
  payload.diabetes       = fd.get("diabetes") === "true";

  setLoading(true);

  try {
    await animatePipeline();
    const response = await apiPredict(payload);
    showResults(response);
  } catch (err) {
    showToast(`❌ ${err.message}`, "error");
    setLoading(false);
    resetPipeline();
  }
}

// ── Pipeline animation ─────────────────────────────────────
async function animatePipeline() {
  $("idleState").classList.add("hidden");
  $("resultState").classList.add("hidden");
  $("loadingState").classList.remove("hidden");

  const steps = ["ps1","ps2","ps3","ps4","ps5"];
  const delays = [0, 600, 1200, 1800, 2400];

  for (let i = 0; i < steps.length; i++) {
    await sleep(delays[i]);
    $(steps[i]).classList.add("active");
  }
  await sleep(800);
}

function resetPipeline() {
  ["ps1","ps2","ps3","ps4","ps5"].forEach(id => {
    $(id).classList.remove("active", "done");
  });
  $("loadingState").classList.add("hidden");
  $("idleState").classList.remove("hidden");
}

// ── Show results ───────────────────────────────────────────
function showResults(response) {
  $("loadingState").classList.add("hidden");

  const r = response.result;

  // Risk banner
  const banner = $("riskBanner");
  banner.className = "risk-banner " + r.risk_level.toLowerCase();
  $("riskValue").textContent    = r.risk_level;
  $("bpCategory").textContent   = r.bp_category;
  $("confidenceVal").textContent = `Confidence: ${r.confidence.toFixed(1)}%`;

  // BP values
  $("sbpVal").textContent  = r.predicted_systolic_bp.toFixed(1);
  $("dbpVal").textContent  = r.predicted_diastolic_bp.toFixed(1);
  $("framVal").textContent = r.framingham_score.toFixed(1) + "%";

  // Recommendations
  const list = $("recsList");
  list.innerHTML = "";
  r.recommendations.forEach((rec, i) => {
    const li = document.createElement("li");
    li.textContent = rec;
    li.style.animationDelay = `${i * 80}ms`;
    list.appendChild(li);
  });

  // Pipeline log
  $("pipelineLog").textContent = JSON.stringify(r.pipeline_log, null, 2);

  $("resultState").classList.remove("hidden");
  setLoading(false);

  // Radar chart
  renderRadarChart(response);
  showToast("✅ Analysis complete!", "success");
}

// ── Metrics section ────────────────────────────────────────
async function loadMetrics() {
  try {
    const data = await apiMetrics();
    const m = data.metrics;

    $("m-acc").textContent = toPercent(m.accuracy);
    $("m-pre").textContent = toPercent(m.precision);
    $("m-rec").textContent = toPercent(m.recall);
    $("m-f1").textContent  = toPercent(m.f1_score);
    $("m-auc").textContent = toPercent(m.roc_auc);

    renderMetricsBar(m);

    const regTable = $("regTable");
    regTable.innerHTML = [
      ["Systolic MAE",  m.mae_sbp.toFixed(2) + " mmHg"],
      ["Diastolic MAE", m.mae_dbp.toFixed(2) + " mmHg"],
      ["Systolic RMSE", m.rmse_sbp.toFixed(2) + " mmHg"],
      ["Diastolic RMSE",m.rmse_dbp.toFixed(2) + " mmHg"],
    ].map(([k, v]) => `
      <div class="reg-row">
        <span>${k}</span>
        <span>${v}</span>
      </div>
    `).join("");
  } catch {
    showToast("Could not load metrics from backend.", "error");
  }
}

// ── Pipeline log toggle ────────────────────────────────────
function toggleLog() {
  $("pipelineLog").classList.toggle("hidden");
}

// ── Helpers ────────────────────────────────────────────────
function setLoading(active) {
  const btn    = $("predictBtn");
  const loader = $("btnLoader");
  const text   = $("btnText");
  btn.disabled = active;
  loader.classList.toggle("active", active);
  text.textContent = active ? "Running Pipeline…" : "Analyse Risk";
}

function showToast(msg, type = "info") {
  const t = $("toast");
  t.textContent = msg;
  t.className = `toast ${type} show`;
  setTimeout(() => t.classList.remove("show"), 4000);
}

function toPercent(val) { return (val * 100).toFixed(1) + "%"; }
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// ── Init ───────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  // Repeat health check every 10s until ready
  const interval = setInterval(async () => {
    try {
      const h = await apiHealth();
      if (h.pipeline_ready) {
        $("statusDot").className = "status-dot ready";
        $("statusText").textContent = "Pipeline Ready";
        clearInterval(interval);
      }
    } catch {}
  }, 10000);
});
