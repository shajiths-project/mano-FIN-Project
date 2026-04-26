const API_BASE = "http://localhost:8000/api/v1";

async function apiPredict(patientData) {
  const resp = await fetch(`${API_BASE}/prediction/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patientData),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${resp.status}`);
  }
  return resp.json();
}

async function apiHealth() {
  const resp = await fetch("http://localhost:8000/health");
  return resp.json();
}

async function apiMetrics() {
  const resp = await fetch(`${API_BASE}/reports/model-metrics`);
  return resp.json();
}
