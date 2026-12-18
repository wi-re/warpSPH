"use strict";

const $ = (id) => document.getElementById(id);
const cases = {
  acoustics: {
    title: "Linear acoustics", scheme: "CRKSPH", nx: 128, duration: 1, max: 2,
    physics: "A small pressure perturbation travels to the right through a periodic ideal gas. Pressure accelerates the gas and the resulting compression carries the wave at the sound speed.",
    equation: "δp = A sin[2π(x − cₛt)/λ]\nδρ = δp/cₛ²\nδv = δp/(ρ₀cₛ)",
    metric: "Velocity L1 / wave amplitude",
    scoring: "Mean absolute velocity error at particle positions, weighted by particle volume m/ρ and divided by the prescribed velocity amplitude."
  },
  sod: {
    title: "Sod shock tube", scheme: "CompSPH", nx: 256, duration: 0.15, max: 0.27,
    physics: "Removing the diaphragm sends a rarefaction into the high-pressure gas and a shock into the low-pressure gas. Between them the contact carries a density jump at continuous pressure and velocity.",
    equation: "p = (γ − 1)ρe\nRiemann state depends on (x − x₀)/t",
    metric: "Volume-weighted density L1",
    scoring: "Mean absolute density error against the exact Riemann solution on the right half of the mirrored periodic box, before waves from the two interfaces meet."
  }
};
const fields = { density: "Density", velocity: "Velocity", pressure: "Pressure" };
const colors = { grid: "#2b3450", tick: "#a5afca", particle: "#62e4cf", reference: "#b6a9ff" };
const format = (value, digits = 4) => Number.isFinite(value) ? Number(value.toPrecision(digits)).toString() : "—";

let selection = "acoustics";
let dataset = null;
let frameIndex = 0;
let field = "density";
let playing = null;
let requestVersion = 0;
let job = null;
let screenPoints = [];

function showNotice(message, error = false) {
  const notice = $("notice");
  notice.textContent = message;
  notice.classList.toggle("error", error);
  notice.hidden = !message;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "The request failed.");
  return payload;
}

function post(body) {
  return {method: "POST", headers: {"Content-Type": "application/json"}, body};
}

function caseUI(name) {
  selection = name;
  for (const button of document.querySelectorAll("[data-case]")) {
    button.setAttribute("aria-pressed", button.dataset.case === name);
  }
  const info = cases[name];
  $("case-title").textContent = info.title;
  $("physics-description").textContent = info.physics;
  $("equation").textContent = info.equation;
  $("metric-label").textContent = info.metric;
  $("metric-info").textContent = info.scoring;
}

function formCase(name) {
  const info = cases[name];
  $("run-case").value = name;
  $("scheme").value = info.scheme;
  $("nx").value = info.nx;
  $("duration").value = info.duration;
  $("duration").max = info.max;
  updateCommand();
}

function formOptions() {
  return {
    scheme: $("scheme").value, nx: Number($("nx").value), duration: Number($("duration").value),
    device: $("device").value, precision: $("precision").value
  };
}

function updateCommand() {
  const name = $("run-case").value;
  const options = formOptions();
  const path = name + ".json";
  const flags = Object.entries(options).map(([key, value]) => "--" + key + " " + value).join(" ");
  $("command").textContent = "python datagen/reference1d/generate.py " + name + " " + flags +
    " --output " + path + "\npython datagen/reference1d/app.py evaluate " + path;
}

function showInputs({ metadata }, evaluation) {
  const c = metadata.initialCondition;
  const display = selection === "acoustics"
    ? [["Pressure amplitude A", format(c.pressureAmplitude)], ["Wavelength λ", format(c.wavelength)],
       ["Sound speed cₛ", format(c.soundSpeed)], ["Reference density ρ₀", format(c.density)]]
    : [["Left (ρ, p, v)", [c.left.density, c.left.pressure, c.left.velocity].map(v => format(v)).join(", ")],
       ["Right (ρ, p, v)", [c.right.density, c.right.pressure, c.right.velocity].map(v => format(v)).join(", ")],
       ["Diaphragm x₀", format(c.diaphragm)], ["Score through t <", format(evaluation.summary.referenceEnd)]];
  display.push(["Ideal-gas γ", format(c.gamma)]);
  $("initial-values").replaceChildren(...display.map(([name, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const definition = document.createElement("dd");
    term.textContent = name;
    definition.textContent = value;
    row.append(term, definition);
    return row;
  }));
}

function wrap(x, domain) {
  const length = domain.max - domain.min;
  return domain.min + ((x - domain.min) % length + length) % length;
}

function offsetFor({ metadata }, key) {
  if (metadata.case !== "acoustics" || key === "velocity") return 0;
  const c = metadata.initialCondition;
  return key === "density" ? c.density : c.density * c.soundSpeed ** 2 / c.gamma;
}

function plotLimits({ trajectory, evaluation }) {
  const [low, high] = evaluation.summary.window;
  return Object.fromEntries(Object.keys(fields).map(key => {
    const offset = offsetFor(trajectory, key);
    let min = Infinity, max = -Infinity;
    const update = (value) => { min = Math.min(min, value - offset); max = Math.max(max, value - offset); };
    for (let i = 0; i < trajectory.frames.length; i++) {
      const frame = trajectory.frames[i];
      frame.x.forEach((x, p) => {
        const coordinate = wrap(x, trajectory.metadata.domain);
        if (coordinate >= low && coordinate <= high) update(frame[key][p]);
      });
      evaluation.frames[i].reference?.[key].forEach(update);
    }
    if (!Number.isFinite(min)) [min, max] = [0, 1];
    const headroom = Math.max(.12 * (max - min), 1e-7);
    return [key, [min - headroom, max + headroom]];
  }));
}

function load(payload, source, download, focus = "end") {
  const oldFrameIndex = frameIndex;
  const wasAtEnd = dataset && frameIndex === dataset.trajectory.frames.length - 1;
  dataset = {...payload, limits: plotLimits(payload)};
  const {trajectory, evaluation} = dataset;
  caseUI(trajectory.metadata.case);
  showInputs(trajectory, evaluation);
  const runtime = trajectory.metadata.requested || {};
  $("run-source").textContent = [source, trajectory.metadata.scheme, runtime.precision].filter(Boolean).join(" · ");
  $("particle-count").textContent = trajectory.particleIds.length.toLocaleString();
  $("download").href = download;
  $("download").hidden = !download;
  const lastFrame = trajectory.frames.length - 1;
  $("time").max = lastFrame;
  $("time").disabled = lastFrame === 0;
  $("play").disabled = lastFrame === 0;
  const nextIndex = focus === "preserve" && !wasAtEnd ? Math.min(oldFrameIndex, lastFrame) : lastFrame;
  displayFrame(nextIndex);
}

async function showSample(name) {
  stopPlayback();
  if (job) job.follow = false;
  const version = ++requestVersion;
  caseUI(name);
  formCase(name);
  showNotice("");
  try {
    const payload = await api("/api/sample/" + name + "/view");
    if (version !== requestVersion) return;
    load(payload, "Example trajectory", "/api/sample/" + name + "/download");
    if (name === "acoustics") displayFrame(Math.floor(payload.trajectory.frames.length / 4));
  } catch (error) {
    if (version === requestVersion) showNotice(error.message, true);
  }
}

function displayFrame(index) {
  if (!dataset) return;
  frameIndex = index;
  $("time").value = index;
  const info = dataset.evaluation.frames[index];
  $("time-value").textContent = "t = " + format(info.time, 5);
  $("metric").textContent = format(info.primary);
  $("field-score").textContent = fields[field] + " L1 " + format(info.l1?.[field]);
  $("mass-drift").textContent = format(100 * info.massRelativeDrift) + "%";
  $("energy-drift").textContent = format(100 * info.energyRelativeDrift) + "%";
  $("profile").setAttribute("aria-label", fields[field] + " plotted against x at t = " + format(info.time));
  $("chart-tip").hidden = true;
  draw();
}

function draw() {
  const canvas = $("profile");
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  if (!dataset) return;

  const {trajectory, evaluation, limits} = dataset;
  const frame = trajectory.frames[frameIndex];
  const score = evaluation.frames[frameIndex];
  const meta = trajectory.metadata;
  const [left, right] = evaluation.summary.window;
  const [bottom, top] = limits[field];
  const offset = offsetFor(trajectory, field);
  const edge = {left: width < 480 ? 72 : 82, right: width - 21, top: 32, bottom: height - 43};
  const sx = (x) => edge.left + (x - left) / (right - left) * (edge.right - edge.left);
  const sy = (y) => edge.bottom - (y - bottom) / (top - bottom) * (edge.bottom - edge.top);
  const ticks = width < 480 ? 4 : 6;
  ctx.font = "12px system-ui, sans-serif";
  ctx.strokeStyle = colors.grid;
  ctx.fillStyle = colors.tick;
  ctx.lineWidth = 1;
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const y = bottom + i * (top - bottom) / 4;
    const yy = sy(y);
    ctx.beginPath(); ctx.moveTo(edge.left, yy); ctx.lineTo(edge.right, yy); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(format(y, 2), edge.left - 8, yy);
  }
  for (let i = 0; i <= ticks; i++) {
    const x = left + i * (right - left) / ticks;
    const xx = sx(x);
    ctx.beginPath(); ctx.moveTo(xx, edge.top); ctx.lineTo(xx, edge.bottom); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(format(x, 3), xx, edge.bottom + 14);
  }
  ctx.textAlign = "left";
  ctx.fillText(fields[field] + (offset ? " perturbation" : ""), edge.left, 14);
  ctx.textAlign = "right";
  ctx.fillText("Position x", edge.right, height - 9);

  const overlay = $("overlay").checked;
  if (overlay && score.reference) {
    ctx.beginPath();
    ctx.strokeStyle = colors.reference;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    evaluation.referenceX.forEach((x, i) => {
      const y = sy(score.reference[field][i] - offset);
      if (i === 0) ctx.moveTo(sx(x), y);
      else ctx.lineTo(sx(x), y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    let last = -Infinity;
    if (score.time > 0 && score.fronts) {
      for (const [name, x] of Object.entries(score.fronts)) {
        const xx = sx(x);
        if (xx - last < 78 || xx < edge.left + 38 || xx > edge.right - 35) continue;
        ctx.strokeStyle = colors.grid;
        ctx.beginPath(); ctx.moveTo(xx, edge.top); ctx.lineTo(xx, edge.bottom); ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(name, xx, edge.top - 8);
        last = xx;
      }
    }
  }

  screenPoints = [];
  ctx.fillStyle = colors.particle;
  ctx.beginPath();
  for (let i = 0; i < frame.x.length; i++) {
    const x = wrap(frame.x[i], meta.domain);
    if (x < left || x > right) continue;
    const y = frame[field][i] - offset;
    const xx = sx(x), yy = sy(y);
    const radius = frame.x.length > 380 ? 1.6 : 2.35;
    ctx.moveTo(xx + radius, yy);
    ctx.arc(xx, yy, radius, 0, 2 * Math.PI);
    screenPoints.push({xx, yy, x, y});
  }
  ctx.fill();
}

function stopPlayback() {
  clearInterval(playing);
  playing = null;
  $("play").textContent = "Play";
}

$("play").addEventListener("click", () => {
  if (!dataset) return;
  if (playing) return stopPlayback();
  if (job) job.follow = false;
  if (frameIndex === dataset.trajectory.frames.length - 1) displayFrame(0);
  $("play").textContent = "Pause";
  playing = setInterval(() => {
    displayFrame(frameIndex + 1);
    if (frameIndex === dataset.trajectory.frames.length - 1) stopPlayback();
  }, 85);
});

$("time").addEventListener("input", (event) => {
  stopPlayback();
  displayFrame(Number(event.target.value));
});
$("overlay").addEventListener("change", draw);
for (const button of document.querySelectorAll("[data-field]")) {
  button.addEventListener("click", () => {
    field = button.dataset.field;
    for (const option of document.querySelectorAll("[data-field]")) {
      option.setAttribute("aria-pressed", option === button);
    }
    displayFrame(frameIndex);
  });
}
for (const button of document.querySelectorAll("[data-case]")) {
  button.addEventListener("click", () => showSample(button.dataset.case));
}

$("profile").addEventListener("pointermove", (event) => {
  const bounds = event.target.getBoundingClientRect();
  let best = null, distance = 22 ** 2;
  for (const point of screenPoints) {
    const d = (event.clientX - bounds.left - point.xx) ** 2 + (event.clientY - bounds.top - point.yy) ** 2;
    if (d < distance) { distance = d; best = point; }
  }
  $("chart-tip").hidden = !best;
  if (best) $("chart-tip").textContent = "x " + format(best.x) + " · " + fields[field] + " " + format(best.y);
});
$("profile").addEventListener("pointerleave", () => { $("chart-tip").hidden = true; });
new ResizeObserver(draw).observe($("profile"));

$("upload-button").addEventListener("click", () => $("upload").click());
$("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  stopPlayback();
  if (job) job.follow = false;
  const version = ++requestVersion;
  showNotice("Evaluating " + file.name + "…");
  try {
    const payload = await api("/api/evaluate", post(file));
    if (version !== requestVersion) return;
    load(payload, file.name, null);
    formCase(payload.trajectory.metadata.case);
    const summary = payload.evaluation.summary;
    showNotice(summary.scoredFrames + " scored frames · last score " + format(summary.finalScore));
  } catch (error) {
    if (version === requestVersion) showNotice(error.message, true);
  }
});

$("run-form").addEventListener("input", updateCommand);
$("run-case").addEventListener("change", (event) => formCase(event.target.value));

async function viewRun(active, status, focus) {
  const payload = await api("/api/jobs/" + active.id + "/view");
  if (active.follow && job === active) {
    const source = {running: "Live trajectory", complete: "New trajectory", failed: "Stopped trajectory"}[status];
    load(payload, source, "/api/jobs/" + active.id + "/download", focus);
  }
}

$("view-run").addEventListener("click", async () => {
  if (!job) return;
  ++requestVersion;
  job.follow = true;
  stopPlayback();
  try {
    await viewRun(job, job.status, "end");
    $("case-title").scrollIntoView({block: "nearest"});
  } catch (error) {
    showNotice(error.message, true);
  }
});

async function poll(active) {
  if (job !== active) return;
  try {
    const info = await api("/api/jobs/" + active.id);
    active.status = info.status;
    $("run-log").textContent = info.log.join("\n");
    const elapsed = info.log.map(line => /^step \d+ \| t=([^ ]+)/.exec(line)).filter(Boolean).at(-1);
    if (elapsed) $("job-progress").value = Math.min(1, Number(elapsed[1]) / active.duration);
    const ended = info.status === "complete" || info.status === "failed";
    $("job-status").textContent = ({
      starting: "Starting the runner…", running: "Running · accepted time " + (elapsed?.[1] || "0"),
      complete: "Simulation complete", failed: "Simulation failed · see the run log"
    })[info.status];
    if (elapsed) $("view-run").disabled = false;
    if (active.follow && elapsed && info.revision > active.revision) {
      try {
        await viewRun(active, info.status, active.revision ? "preserve" : "end");
        active.revision = info.revision;
      } catch (error) {
        if (ended) showNotice(error.message, true);
      }
    }
    if (ended) {
      if (info.status === "failed") $("log-details").open = true;
      if (info.status === "complete") $("job-progress").value = 1;
      $("launch").disabled = false;
      return;
    }
  } catch (error) {
    showNotice(error.message, true);
  }
  window.setTimeout(() => poll(active), 750);
}

$("run-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("launch").disabled = true;
  stopPlayback();
  showNotice("");
  const name = $("run-case").value;
  const options = formOptions();
  try {
    const response = await api("/api/jobs", post(JSON.stringify({case: name, options})));
    requestVersion++;
    job = {id: response.job, duration: options.duration, revision: 0, follow: true};
    sessionStorage.setItem("referenceFlowJob", JSON.stringify({id: job.id, duration: job.duration}));
    $("progress-box").hidden = false;
    $("job-progress").value = 0;
    $("job-status").textContent = "Starting the runner…";
    $("view-run").disabled = true;
    $("run-log").textContent = "";
    $("log-details").open = false;
    poll(job);
  } catch (error) {
    showNotice(error.message, true);
    $("launch").disabled = false;
  }
});

async function openBench() {
  await showSample("acoustics");
  const saved = JSON.parse(sessionStorage.getItem("referenceFlowJob") || "null");
  if (!saved) return;
  try {
    await api("/api/jobs/" + saved.id);
  } catch {
    sessionStorage.removeItem("referenceFlowJob");
    return;
  }
  job = {...saved, revision: 0, follow: true};
  $("progress-box").hidden = false;
  $("launch").disabled = true;
  poll(job);
}

openBench();
