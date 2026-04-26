let radarChart = null;
let metricsBarChart = null;

// ── Radar chart for risk factor visualisation ──────────────
function renderRadarChart(data) {
  const ctx = document.getElementById("radarChart").getContext("2d");
  if (radarChart) radarChart.destroy();

  const sbp   = data.result.predicted_systolic_bp;
  const dbp   = data.result.predicted_diastolic_bp;
  const frs   = data.result.framingham_score;
  const conf  = data.result.confidence;

  // Normalise to 0-10 scale for display
  const norm = (v, lo, hi) => Math.round(((v - lo) / (hi - lo)) * 10 * 10) / 10;

  radarChart = new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["Systolic BP", "Diastolic BP", "CVD Risk", "Confidence", "Risk Score"],
      datasets: [{
        label: "Patient Profile",
        data: [
          norm(sbp,  80, 200),
          norm(dbp,  50, 130),
          norm(frs,   0,  50),
          norm(conf, 50, 100),
          norm((sbp + dbp) / 2, 60, 170),
        ],
        backgroundColor: "rgba(99,102,241,0.2)",
        borderColor: "rgba(99,102,241,0.9)",
        borderWidth: 2,
        pointBackgroundColor: "#6366f1",
        pointRadius: 4,
      }],
    },
    options: {
      responsive: true,
      scales: {
        r: {
          min: 0, max: 10, ticks: { stepSize: 2 },
          grid:        { color: "rgba(255,255,255,0.07)" },
          angleLines:  { color: "rgba(255,255,255,0.07)" },
          pointLabels: { color: "#8899bb", font: { size: 11 } },
          ticks:       { color: "#4a607a", backdropColor: "transparent", font: { size: 9 } },
        },
      },
      plugins: {
        legend: { labels: { color: "#8899bb", font: { size: 11 } } },
      },
    },
  });
}

// ── Bar chart for classification metrics ──────────────────
function renderMetricsBar(metrics) {
  const ctx = document.getElementById("metricsBar").getContext("2d");
  if (metricsBarChart) metricsBarChart.destroy();

  metricsBarChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
      datasets: [{
        label: "Score",
        data: [
          metrics.accuracy, metrics.precision, metrics.recall,
          metrics.f1_score, metrics.roc_auc,
        ],
        backgroundColor: [
          "rgba(99,102,241,0.8)",
          "rgba(139,92,246,0.8)",
          "rgba(16,185,129,0.8)",
          "rgba(245,158,11,0.8)",
          "rgba(236,72,153,0.8)",
        ],
        borderRadius: 6,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          min: 0.8, max: 1.0,
          grid:  { color: "rgba(255,255,255,0.05)" },
          ticks: { color: "#8899bb", font: { size: 10 } },
        },
        x: {
          grid:  { display: false },
          ticks: { color: "#8899bb", font: { size: 11 } },
        },
      },
    },
  });
}
