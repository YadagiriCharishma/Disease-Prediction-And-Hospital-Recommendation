const symptomInput = document.getElementById("symptom-input");
const autocomplete = document.getElementById("autocomplete");
const selectedSymptomsWrap = document.getElementById("selected-symptoms");
const symptomCount = document.getElementById("symptom-count");
const predictBtn = document.getElementById("predict-btn");
const resetBtn = document.getElementById("reset-btn");
const errorEl = document.getElementById("error");
const loadingEl = document.getElementById("loading");
const resultCard = document.getElementById("result-card");
const predictionsEl = document.getElementById("predictions");
const limeText = document.getElementById("lime-text");
const aiSummary = document.getElementById("ai-summary");
const hospitalsCard = document.getElementById("hospitals-card");
const hospitalsEl = document.getElementById("hospitals");
const downloadCard = document.getElementById("download-card");
const downloadLink = document.getElementById("download-report-link");
const otherHistory = document.getElementById("other-history");
const locationInput = document.getElementById("location");
const useGpsBtn = document.getElementById("use-gps-btn");
const useCityBtn = document.getElementById("use-city-btn");
const locationStatus = document.getElementById("location-status");

let allSymptoms = [];
let selectedSymptoms = [];
let highlightedIndex = -1;
const historySet = new Set();

function asBulletList(items) {
  if (!items || !items.length) return "Not available.";
  return `<ul>${items.map((i) => `<li>${i}</li>`).join("")}</ul>`;
}

function renderSymptoms() {
  selectedSymptomsWrap.innerHTML = selectedSymptoms
    .map((s) => `<span class="pill">${s}</span>`)
    .join("");
  symptomCount.textContent = `Number of symptoms: ${selectedSymptoms.length}`;
}

function showSuggestions(query) {
  if (!query) {
    autocomplete.innerHTML = "";
    return;
  }
  const options = allSymptoms.filter((s) => s.includes(query.toLowerCase())).slice(0, 8);
  autocomplete.innerHTML = options.map((s) => `<li>${s}</li>`).join("");
  highlightedIndex = -1;
}

function addSymptom(symptom) {
  if (!selectedSymptoms.includes(symptom)) selectedSymptoms.push(symptom);
  renderSymptoms();
}

async function reverseGeocode(lat, lon) {
  try {
    const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`;
    const response = await fetch(url, {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) throw new Error("reverse geocode failed");
    const data = await response.json();
    const a = data.address || {};
    return a.city || a.town || a.village || a.county || data.display_name || `${lat},${lon}`;
  } catch {
    return `${lat},${lon}`;
  }
}

async function loadSymptoms() {
  const response = await fetch("/api/symptoms");
  const data = await response.json();
  allSymptoms = (data.symptoms || []).map((s) => String(s).toLowerCase());
}

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const val = chip.dataset.chip;
    chip.classList.toggle("active");
    if (chip.classList.contains("active")) historySet.add(val);
    else historySet.delete(val);
    otherHistory.hidden = !historySet.has("Other");
  });
});

useCityBtn?.addEventListener("click", () => {
  const value = locationInput?.value.trim();
  if (!value) {
    if (locationStatus) locationStatus.textContent = "Enter a city name first.";
    return;
  }
  if (locationStatus) locationStatus.textContent = `Using typed location: ${value}`;
});

useGpsBtn?.addEventListener("click", async () => {
  if (!navigator.geolocation) {
    if (locationStatus) locationStatus.textContent = "Geolocation is not supported in this browser.";
    return;
  }
  if (locationStatus) locationStatus.textContent = "Getting your live location...";
  navigator.geolocation.getCurrentPosition(
    async (position) => {
      const lat = position.coords.latitude.toFixed(6);
      const lon = position.coords.longitude.toFixed(6);
      const cityText = await reverseGeocode(lat, lon);
      if (locationInput) locationInput.value = cityText;
      if (locationStatus) locationStatus.textContent = `Using live location: ${cityText}`;
    },
    (err) => {
      const typed = locationInput?.value.trim();
      const codeMap = {
        1: "Location permission denied.",
        2: "Location unavailable.",
        3: "Location request timed out.",
      };
      const reason = codeMap[err.code] || "Unable to get live location.";
      if (typed) {
        if (locationStatus) locationStatus.textContent = `${reason} Using typed location: ${typed}`;
        return;
      }
      if (locationInput) locationInput.value = "Visakhapatnam";
      if (locationStatus) {
        locationStatus.textContent = `${reason} Using fallback location: Visakhapatnam`;
      }
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
  );
});

symptomInput?.addEventListener("input", (e) => showSuggestions(e.target.value.trim().toLowerCase()));
symptomInput?.addEventListener("keydown", (e) => {
  const items = Array.from(autocomplete.querySelectorAll("li"));
  if (e.key === "ArrowDown") {
    highlightedIndex = Math.min(highlightedIndex + 1, items.length - 1);
  } else if (e.key === "ArrowUp") {
    highlightedIndex = Math.max(highlightedIndex - 1, 0);
  } else if (e.key === "Enter") {
    e.preventDefault();
    if (highlightedIndex >= 0 && items[highlightedIndex]) addSymptom(items[highlightedIndex].textContent);
    else if (symptomInput.value.trim()) addSymptom(symptomInput.value.trim().toLowerCase());
    symptomInput.value = "";
    autocomplete.innerHTML = "";
  }
  items.forEach((li, i) => li.classList.toggle("active", i === highlightedIndex));
});

autocomplete?.addEventListener("click", (e) => {
  if (e.target.tagName === "LI") {
    addSymptom(e.target.textContent);
    symptomInput.value = "";
    autocomplete.innerHTML = "";
  }
});

predictBtn?.addEventListener("click", async () => {
  errorEl.textContent = "";
  if (!selectedSymptoms.length) {
    errorEl.textContent = "Please select at least one symptom.";
    return;
  }
  loadingEl.hidden = false;
  try {
    const history = Array.from(historySet);
    if (history.includes("Other") && otherHistory.value.trim()) history.push(otherHistory.value.trim());
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        location: document.getElementById("location").value.trim(),
        duration_days: Number(document.getElementById("duration").value || 1),
        symptoms: selectedSymptoms,
        disease_history: history,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");

    predictionsEl.innerHTML = (data.predictions || []).map((p) => `
      <div class="prediction-item">
        <h4>${p.disease} - ${p.probability}% (${p.risk_classification})</h4>
        <p>${p.description}</p>
        <p><strong>Specialist:</strong> ${p.specialist}</p>
        <div><strong>Before Precautions:</strong>${asBulletList(p.precautions_before || [])}</div>
        <div><strong>After Precautions:</strong>${asBulletList(p.precautions_after || [])}</div>
        <p><strong>Diet:</strong> ${p.diet_recommendation}</p>
      </div>`).join("");

    hospitalsEl.innerHTML = (data.hospitals || []).map((h) => `
      <div class="hospital-item">
        <strong>${h.name}</strong><br>
        ${h.address}<br>
        ${h.link ? `<a class="hospital-link" href="${h.link}" target="_blank" rel="noopener noreferrer">View on Map</a>` : ""}
        ${h.directions_link ? `<a class="hospital-link" href="${h.directions_link}" target="_blank" rel="noopener noreferrer">Get Directions</a>` : ""}
        ${h.website_link ? `<a class="hospital-link" href="${h.website_link}" target="_blank" rel="noopener noreferrer">View Website</a>` : ""}
      </div>
    `).join("") || "<p>No hospitals found.</p>";

    limeText.textContent = data.lime_explanation || "Not available.";
    aiSummary.textContent = data.ai_summary || "Not available.";
    downloadLink.href = data.report_url || "#";
    resultCard.hidden = false;
    hospitalsCard.hidden = false;
    downloadCard.hidden = false;
  } catch (err) {
    errorEl.textContent = err.message;
  } finally {
    loadingEl.hidden = true;
  }
});

resetBtn?.addEventListener("click", () => {
  selectedSymptoms = [];
  historySet.clear();
  document.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
  otherHistory.value = "";
  otherHistory.hidden = true;
  resultCard.hidden = true;
  hospitalsCard.hidden = true;
  downloadCard.hidden = true;
  renderSymptoms();
});

loadSymptoms().catch(() => {});
