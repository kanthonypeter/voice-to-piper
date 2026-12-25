// voice-to-piper page logic: no framework, no build step.
const $ = (s) => document.querySelector(s);
const STAGES = ["start", "sample", "preview", "train"];
const TRAINING = ["starting", "generating", "filtering", "queued", "training", "exporting", "cancelling"];
let job = null;
let recording = false;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
  return body;
}

function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function line(cls, text) { return `<li class="${cls}">${cls === "ok" ? "✓" : cls === "warn" ? "!" : cls === "fail" ? "✕" : ""} ${esc(text)}</li>`; }
function busy(el, text) { el.innerHTML = `<span class="busy">${esc(text)}</span>`; }

// ---------- rendering ----------
function render() {
  const stage = job ? job.stage : "start";
  const idx = STAGES.indexOf(stage);
  const own = job ? job.mode === "own" : $("input[name=mode]:checked")?.value === "own";
  document.querySelectorAll("#steps li").forEach((li, i) => {
    li.classList.toggle("done", i < idx);
    li.classList.toggle("current", i === idx);
    if (li.dataset.step === "preview") li.hidden = own;  // own recordings: nothing is cloned, so no preview
  });
  STAGES.forEach((s, i) => {
    const section = $(`#s-${s}`);
    section.inert = i > idx || (s === "start" && !!job) || (recording && i > 1);
    section.classList.toggle("locked", section.inert);
  });
  $("#s-preview").hidden = own;
  $("#own-upload").hidden = !own;
  $("#clone-record").hidden = own;
  $("#delete-link").hidden = !job || recording;
  $("#s-projects").inert = recording;
  $("#s-train").hidden = !job || (own && !job.dataset && job.train?.status !== "done");
  const viewKey = job ? `${job.id}/${job.recordings_deleted || ""}` : "";
  if ($("#s-sample").dataset.voice !== viewKey) {
    $("#s-sample").dataset.voice = viewKey;
    for (const id of ["#sample-audio", "#try-audio"]) {
      const player = $(id);
      player.pause(); player.removeAttribute("src"); player.load(); delete player.dataset.src; player.hidden = true;
    }
    for (const id of ["#sample-result", "#dataset-result", "#review-result", "#review-list",
                      "#preview-list", "#preview-result", "#final-list", "#try-note", "#start-result"]) $(id).replaceChildren();
    $("#review").hidden = $("#approve-row").hidden = $("#final").hidden = true;
    $("#try-text").value = "";
    $("#review-note").textContent = "";
    $("#download-btn").removeAttribute("href");
    reviewFor = tiersFor = null;
    reviewChanged = false;
  }
  if (!job) return;
  $("#voice-name").value = job.name || "";
  const how = document.querySelector(`input[name=mode][value="${job.mode}"]`);  // a reopened voice shows how it was made
  if (how) how.checked = true;
  $("#ack").checked = !!job.acknowledged;
  if (window.__script) renderTiers(own && job.dataset ? job.dataset : null);
  const ds = job.dataset, sp = job.split || {};
  const working = TRAINING.includes(job.train?.status) || sp.status === "running" ||
    ["running", "queued"].includes(job.preview?.status);
  $("#dataset-file").disabled = working;
  $("#clone-record .recorder").inert = working;
  if (sp.status === "running") busy($("#dataset-result"), sp.total ? `${sp.step}: ${dur(sp.done || 0)} of ${dur(sp.total)}…` : `${sp.step || "Reading your recording"}…`);
  else if (sp.status === "error") $("#dataset-result").innerHTML = `<ul>${line("fail", sp.message)}</ul>`;
  else if (ds) $("#dataset-result").innerHTML = `<ul>${line("ok", `${ds.clips} clips, ${ds.minutes} minutes of speech.`)}</ul>`;
  renderReview();

  const s = job.sample;
  if (s && !own) {
    const items = s.issues.map((i) => line(i.level, i.message));
    if (s.ok && !s.issues.length) items.push(line("ok", "Sounds good."));
    else if (s.ok) items.unshift(line("ok", "Good enough to use."));
    items.push(`<li class="busy-none" style="color:var(--muted)">${s.metrics.speech_seconds ?? "?"} s of speech · noise gap ${s.metrics.snr_db ?? "?"} dB</li>`);
    $("#sample-result").innerHTML = `<ul>${items.join("")}</ul>`;
    // Only reload the player when the sample itself changed (polling must not restart playback).
    const a = $("#sample-audio"), src = `/api/jobs/${job.id}/files/sample.wav?v=${s.metrics.seconds}-${s.metrics.snr_db}`;
    a.hidden = false; if (a.dataset.src !== src) { a.dataset.src = src; a.src = src; }
  } else {
    $("#sample-result").replaceChildren();
    const a = $("#sample-audio");
    if (a.hasAttribute("src")) { a.pause(); a.removeAttribute("src"); delete a.dataset.src; }
    a.hidden = true;
  }

  const p = job.preview || {};
  const pr = $("#preview-result");
  $("#preview-btn").disabled = working || !s?.ok;
  if (p.status === "queued") busy(pr, "Waiting to start…");
  else if (p.status === "running") busy(pr, `Working: ${p.step || ""}…`);
  else if (p.status === "error") pr.innerHTML = `<ul>${line("fail", "Preview failed: " + p.message)}</ul>`;
  else pr.innerHTML = "";
  if (p.status === "done") {
    $("#preview-list").innerHTML = (p.files || []).map((f, i) =>
      `<div class="preview-item"><p>“${esc(window.__script.preview[i])}”</p>
       <audio controls src="/api/jobs/${job.id}/files/${f}?t=${job.created}"></audio></div>`).join("");
    $("#approve-row").hidden = job.approved === true;
    if (job.approved === true) pr.innerHTML = `<ul>${line("ok", "Preview approved.")}</ul>`;
  } else {
    $("#preview-list").innerHTML = ""; $("#approve-row").hidden = true;
  }
  renderTrain();
}

function dur(s) {
  if (s < 90) return `${Math.max(1, Math.round(s))} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  if (s < 172800) return `${Math.round(s / 3600)} h`;
  return `${(s / 86400).toFixed(1)} days`;
}
function fmtTime(s) { return s == null ? "" : `about ${dur(s)} left`; }

// ---------- projects: every voice on this computer ----------
let projects = [];
function ordinal(n) { return n === 1 ? "next" : `${n}${n === 2 ? "nd" : n === 3 ? "rd" : "th"} in line`; }
function projectState(v) {
  const t = v.train || {}, p = v.preview || {};
  if (t.status === "queued") return `Waiting to train (${ordinal(v.place_in_line || 1)})`;
  if (TRAINING.includes(t.status)) {
    const count = t.total && t.status !== "training" ? ` · ${t.done || 0} of ${t.total}` : "";
    return `${t.step || "Working"}${count}${t.eta_seconds ? " · " + fmtTime(t.eta_seconds) : ""}`;
  }
  if (t.status === "done") return "Ready to download";
  if (t.status === "cancelled") return "Paused";
  if (t.status === "error") return "Stopped with an error";
  if (p.status === "queued" || p.status === "running") return "Making the preview";
  return { sample: "Recording", preview: "Listening to the preview", train: "Ready to train" }[v.stage] || "";
}
function renderProjects() {
  $("#s-projects").hidden = projects.length === 0;
  $("#project-list").innerHTML = projects.map((v) => {
    const t = v.train || {};
    const active = TRAINING.includes(t.status) && t.status !== "queued";
    return `<li data-id="${esc(v.id)}" class="${job && job.id === v.id ? "current" : ""}"><b>${esc(v.name)}</b>` +
      `<span class="state${active ? " active" : ""}">${esc(projectState(v))}</span></li>`;
  }).join("");
}
let projectTimer = null;
async function refreshProjects() {
  clearTimeout(projectTimer);
  try { projects = (await api("/api/jobs")).jobs; renderProjects(); } catch { /* keep the last list */ }
  const anyActive = projects.some((v) => TRAINING.includes((v.train || {}).status) ||
    ["queued", "running"].includes((v.preview || {}).status));
  if (document.visibilityState === "visible") projectTimer = setTimeout(refreshProjects, anyActive ? 5000 : 30000);
}
$("#project-list").addEventListener("click", async (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li) return;
  try {
    job = await api(`/api/jobs/${li.dataset.id}`);
    localStorage.setItem("c2p-job", job.id);
    render(); renderProjects(); refresh();
  } catch (err) { refreshProjects(); }
});
$("#new-btn").addEventListener("click", () => {
  job = null; localStorage.removeItem("c2p-job");
  $("#ack").checked = false; $("#start-btn").disabled = true; $("#voice-name").value = "";
  defaultMode(); clearTimeout(pollTimer); renderProjects();
  $("#s-start").scrollIntoView({ behavior: "smooth" });
});

function renderTrain() {
  const t = job.train || {};
  const active = TRAINING.includes(t.status);
  $("#train-btn").disabled = active || t.status === "done" || job.split?.status === "running" || !job.approved;
  $("#train-btn").textContent = t.status === "error" ? "Try again (continues from the last save)"
    : t.status === "cancelled" ? "Resume" : "Start training";
  const cancel = $("#cancel-btn");
  cancel.hidden = !active;
  $("#pause-note").hidden = !active;
  cancel.disabled = t.status === "cancelling";
  cancel.textContent = t.status === "cancelling" ? "Saving…" : t.status === "queued" ? "Take out of the line" : "Pause";
  document.querySelectorAll("#tier-list input").forEach((i) => { i.disabled = active; if (t.tier) i.checked = i.value === t.tier; });
  const bar = $("#train-progress");
  if (active) {
    const pct = t.total ? Math.round((100 * (t.done || 0)) / t.total) : null;
    const count = t.total && t.status !== "training" ? ` (${t.done || 0} of ${t.total})` : "";
    busy($("#train-result"), `${t.step || "Working"}${count}${t.eta_seconds ? " · " + fmtTime(t.eta_seconds) : ""}`);
    bar.hidden = pct == null; bar.firstElementChild.style.width = `${pct || 0}%`;
  } else {
    bar.hidden = true;
    if (t.status === "error") $("#train-result").innerHTML = `<ul>${line("fail", t.message || "Training failed")}</ul>`;
    else if (t.status === "cancelled") $("#train-result").innerHTML = `<ul>${line("warn", "Paused. Progress is saved; Resume continues from the last save.")}</ul>`;
    else if (t.status === "done") $("#train-result").innerHTML = `<ul>${line("ok", t.generated ? `Trained on ${t.kept} of ${t.generated} sentences.` : "Trained on your recordings.")}</ul>`;
    else $("#train-result").innerHTML = "";
  }
  const fin = $("#final");
  fin.hidden = t.status !== "done";
  if (t.status === "done") {
    const sims = t.similarity || [];
    const avg = sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : 0;
    $("#final-note").textContent = sims.length
      ? `Automated speaker similarity score of ${Math.round(avg * 100)} / 100. Listen to the samples to judge the match.`
      : "Listen to the samples to check your voice.";
    $("#final-list").innerHTML = (t.files || []).map((f, i) =>
      `<div class="preview-item"><p>“${esc(window.__script.preview[i])}”</p>
       <audio controls src="/api/jobs/${job.id}/out/${f}?t=${t.finished}"></audio></div>`).join("");
    $("#download-btn").href = `/api/jobs/${job.id}/download`;
    $("#delete-rec-btn").hidden = !!job.recordings_deleted;
    $("#delete-rec-note").textContent = job.recordings_deleted
      ? "Recordings removed from the server. The finished voice is still here." +
        (job.engine_copy_left ? ` Check the cloning app for a remaining copy named "${job.engine_copy_left}".` : "")
      : "Removes the recordings, training clips and checkpoints from the server. The finished voice stays available.";
  }
}

// Own recordings cut from one long recording: the clips with words Whisper was unsure of, to listen to and correct
// before training. Redrawn only when the list itself changes, so polling never wipes what is being typed.
let reviewFor = null;
let reviewChanged = false;  // corrections not yet saved: Start training saves them first, so they are not lost
function renderReview() {
  const r = (job && job.review) || [], box = $("#review");
  box.hidden = !r.length;
  const key = JSON.stringify([job && job.id, r, !!(job && job.train)]);
  if (!r.length || reviewFor === key) return;
  reviewFor = key;
  reviewChanged = false;
  const locked = !!job.train, open = r.filter((c) => !c.checked).length;
  $("#review-note").textContent = locked ? "These transcripts were used for training."
    : open ? `Whisper wrote down what you say. Listen to these ${r.length} clips (Whisper was unsure of some words, or heard something else when it listened to the clip on its own), and correct the text if it is wrong, or tick Leave out.`
    : `All ${r.length} clips checked.`;
  $("#review-list").innerHTML = r.map((c) => `<div class="preview-item review-item">
      <audio controls preload="none" src="/api/jobs/${job.id}/clips/${esc(c.id)}"></audio>
      <input data-id="${esc(c.id)}" value="${esc(c.text)}" ${locked || c.left_out ? "disabled" : ""} aria-label="Text of clip ${esc(c.id)}">
      <label class="leave"><input type="checkbox" class="leave-out" data-id="${esc(c.id)}" ${c.left_out ? "checked" : ""} ${locked ? "disabled" : ""}> Leave out</label>
      <p class="note unsure">${c.left_out ? "Left out." : c.checked ? "Checked." : c.unsure.length ? `Unsure: ${c.unsure.map(esc).join(", ")}` : ""}</p>
      ${c.heard && !c.checked && !locked ? `<p class="note unsure">Heard on its own: “${esc(c.heard)}” <button class="use-heard" data-heard="${esc(c.heard)}">Use this</button></p>` : ""}</div>`).join("");
  $("#review-save").disabled = $("#review-all").disabled = locked;
  syncLeaveAll();
}
// "Leave out all" ticks every clip; it shows ticked, unticked or partly ticked as the clips are.
function syncLeaveAll() {
  const boxes = [...document.querySelectorAll("#review-list .leave-out")], on = boxes.filter((b) => b.checked).length;
  $("#review-all").checked = !!boxes.length && on === boxes.length;
  $("#review-all").indeterminate = on > 0 && on < boxes.length;
}
function leaveOut(box, on) {
  box.checked = on;
  box.closest(".review-item").querySelector("input:not(.leave-out)").disabled = on;
}
$("#review-list").addEventListener("click", (e) => {  // "Use this": the text Whisper heard in the clip on its own
  if (!e.target.classList.contains("use-heard")) return;
  e.target.closest(".review-item").querySelector("input:not(.leave-out)").value = e.target.dataset.heard;
  reviewChanged = true;
});
$("#review-list").addEventListener("input", () => { reviewChanged = true; });
$("#review-all").addEventListener("change", (e) => {
  document.querySelectorAll("#review-list .leave-out").forEach((b) => leaveOut(b, e.target.checked));
  syncLeaveAll();
  reviewChanged = true;
});
$("#review-list").addEventListener("change", (e) => {
  if (!e.target.classList.contains("leave-out")) return;
  reviewChanged = true;
  leaveOut(e.target, e.target.checked);
  syncLeaveAll();
});
async function saveReview() {  // true when saved
  const id = job.id;
  const texts = {};  // every listed clip: saving says they were all checked; a ticked or empty one is left out
  document.querySelectorAll("#review-list .review-item").forEach((item) => {
    const text = item.querySelector("input:not(.leave-out)"), leave = item.querySelector(".leave-out");
    texts[text.dataset.id] = leave.checked ? "" : text.value;
  });
  try {
    const updated = await api(`/api/jobs/${id}/transcripts`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ texts }) });
    if (job?.id !== id) return false;
    job = updated;
    reviewChanged = false;
    $("#review-result").innerHTML = `<ul>${line("ok", "Saved.")}</ul>`; render();
    return true;
  } catch (err) { $("#review-result").innerHTML = `<ul>${line("fail", err.message)}</ul>`; return false; }
}
$("#review-save").addEventListener("click", saveReview);

// Training options. Cloning: the tiers differ in how many sentences are cloned. Own recordings: nothing is cloned,
// so every tier trains the same way; show one option (plus the hidden test tier where a site offers it).
let tiersFor = undefined;
function renderTiers(ds) {
  const clips = ds ? ds.clips : null, speech = ds ? ds.seconds || ds.minutes * 60 : null;
  if (tiersFor === `${clips}/${speech}`) return;
  tiersFor = `${clips}/${speech}`;
  const sc = window.__script, est = window.__est;
  const byId = Object.fromEntries(((est && est.tiers) || []).map((t) => [t.id, t]));
  let tiers = sc.tiers;
  if (clips) {
    const full = tiers.find((t) => !t.epochs);
    tiers = tiers.filter((t) => t.epochs).concat(full ? [full] : []);
  }
  const dflt = clips ? tiers.length - 1 : sc.device === "cpu" ? 0 : Math.min(1, tiers.length - 1);
  $("#tier-list").innerHTML = tiers.map((t, i) => {
    const e = byId[t.id];
    let text;
    if (clips) {
      const setup = est ? est.setup_seconds || 0 : 0;
      // The engine sizes training from the length of the clips: the time follows minutes of speech.
      const secs = est ? setup + (t.epochs ? (e.train_seconds - setup) * clips / t.sentences : est.train_seconds_per_speech_second * speech) : null;
      text = `<b>${t.epochs ? esc(t.label) : "Train"}</b> · your ${clips} clips${secs ? ` · training about ${dur(secs)}` : ""}`;
    } else {
      text = `<b>${esc(t.label)}</b> · ${t.sentences} sentences${e ? ` · cloning about ${dur(e.clone_seconds)}, training about ${dur(e.train_seconds)}` : ""}`;
    }
    return `<label><input type="radio" name="q" value="${t.id}" ${i === dflt ? "checked" : ""}> ${text}</label>`;
  }).join("");
}

// One polling loop at a time. It survives failed requests (phones pause pages in the background, and the
// request that was in flight then fails) and restarts immediately when the page becomes visible again.
let pollTimer = null;
function busyNow() {
  const st = job && job.preview && job.preview.status, ts = job && job.train && job.train.status;
  if (st === "queued" || st === "running") return 2000;
  if (ts === "cancelling" || (job.split && job.split.status === "running")) return 2000;
  if (TRAINING.includes(ts)) return 5000;
  return 0;
}
async function refresh() {
  clearTimeout(pollTimer); pollTimer = null;
  if (!job) return;
  const id = job.id;
  try {
    const updated = await api(`/api/jobs/${id}`);
    if (job?.id !== id) return;
    job = updated;
    render();
  } catch (e) {
    pollTimer = setTimeout(refresh, 4000);  // network hiccup: keep trying
    return;
  }
  const wait = busyNow();
  if (wait) pollTimer = setTimeout(refresh, wait);
}
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") { refresh(); refreshProjects(); } });
window.addEventListener("pageshow", () => refresh());
window.addEventListener("online", () => refresh());

async function ensureJob() {
  if (!job) throw new Error("Start from the first screen.");
  return job;
}
document.querySelectorAll("input[name=mode]").forEach((input) => input.addEventListener("change", render));
$("#ack").addEventListener("change", (e) => { $("#start-btn").disabled = !e.target.checked; });
$("#start-btn").addEventListener("click", async () => {
  if (job || !$("#ack").checked) return;
  $("#start-btn").disabled = true;
  const mode = (document.querySelector("input[name=mode]:checked") || {}).value;
  try {
    job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, acknowledged: $("#ack").checked, name: $("#voice-name").value }) });
    localStorage.setItem("c2p-job", job.id);
    render(); refreshProjects(); $("#s-sample").scrollIntoView({ behavior: "smooth" });
  } catch (e) { $("#start-result").innerHTML = `<ul>${line("fail", e.message)}</ul>`; }
  finally { $("#start-btn").disabled = !!job || !$("#ack").checked; }
});
$("#dataset-file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (!f || !job?.acknowledged || job.mode !== "own") return;
  const id = job.id;
  busy($("#dataset-result"), `Uploading ${f.name}…`);
  const fd = new FormData(); fd.append("file", f, f.name);
  try {
    const result = await api(`/api/jobs/${id}/dataset`, { method: "POST", body: fd });
    if (job?.id !== id) return;
    job = result; render(); refresh();
  } catch (err) { if (job?.id === id) $("#dataset-result").innerHTML = `<ul>${line("fail", err.message)}</ul>`; }
});

// ---------- uploads ----------
async function send(target, blob, name) {
  const { id } = await ensureJob();
  const el = $(`#${target}-result`);
  busy(el, "Checking your recording…");
  const fd = new FormData(); fd.append("file", blob, name);
  try {
    const result = await api(`/api/jobs/${id}/${target}`, { method: "POST", body: fd });
    if (job?.id !== id) return;
    job = result; render();
  } catch (e) { if (job?.id === id) el.innerHTML = `<ul>${line("fail", e.message)}</ul>`; }
}

// ---------- recorder ----------
function setupRecorder(box) {
  const target = box.dataset.target;
  const btn = box.querySelector(".rec"), timer = box.querySelector(".timer"), bar = box.querySelector(".meter span");
  let rec = null, stream = null, t0 = 0, tick = null, ctx = null;
  box.querySelector("input[type=file]").addEventListener("change", (e) => {
    const f = e.target.files[0]; if (f) send(target, f, f.name); e.target.value = "";
  });
  btn.addEventListener("click", async () => {
    if (rec && rec.state === "recording") { rec.stop(); return; }
    if (!job?.acknowledged || job.mode !== "clone") return;
    const recordingFor = job.id;
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      alert("Recording needs a secure page (https or localhost). Use “upload” instead."); return;
    }
    btn.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (e) { alert("Microphone not available: " + e.message); return; }
    finally { btn.disabled = false; }
    if (job?.id !== recordingFor) { stream.getTracks().forEach((t) => t.stop()); return; }
    ctx = new AudioContext();
    const an = ctx.createAnalyser(); an.fftSize = 1024; ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize);
    const chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      clearInterval(tick); stream.getTracks().forEach((t) => t.stop()); ctx.close();
      recording = false;
      box.querySelector("input[type=file]").disabled = false;
      render();
      btn.textContent = "● Record again"; btn.classList.remove("on"); bar.style.width = "0";
      if (job?.id !== recordingFor) return;
      const type = rec.mimeType || "audio/webm";
      send(target, new Blob(chunks, { type }), type.includes("mp4") ? "rec.m4a" : type.includes("ogg") ? "rec.ogg" : "rec.webm");
    };
    rec.start(); t0 = Date.now();
    recording = true; render();
    box.querySelector("input[type=file]").disabled = true;
    btn.textContent = "■ Stop"; btn.classList.add("on");
    tick = setInterval(() => {
      const s = Math.floor((Date.now() - t0) / 1000);
      timer.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      an.getFloatTimeDomainData(buf);
      let peak = 0; for (const v of buf) peak = Math.max(peak, Math.abs(v));
      bar.style.width = `${Math.min(100, peak * 140)}%`;
      if (s >= 90) rec.stop();
    }, 80);
  });
}

// ---------- buttons ----------
$("#preview-btn").addEventListener("click", async () => {
  try { job = await api(`/api/jobs/${job.id}/preview`, { method: "POST" }); render(); clearTimeout(pollTimer); pollTimer = setTimeout(refresh, 1500); }
  catch (e) { $("#preview-result").innerHTML = `<ul>${line("fail", e.message)}</ul>`; }
});
async function approve(ok) {
  job = await api(`/api/jobs/${job.id}/approve`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ approved: ok }) });
  render();
  if (!ok) $("#s-sample").scrollIntoView({ behavior: "smooth" });
}
$("#train-btn").addEventListener("click", async () => {
  const tier = (document.querySelector("#tier-list input:checked") || {}).value;
  if (reviewChanged && !$("#review").hidden && !(await saveReview())) return;  // corrections first, or nothing
  try {
    job = await api(`/api/jobs/${job.id}/train`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tier }) });
    render(); refreshProjects(); clearTimeout(pollTimer); pollTimer = setTimeout(refresh, 3000);
  } catch (e) { $("#train-result").innerHTML = `<ul>${line("fail", e.message)}</ul>`; }
});
$("#cancel-btn").addEventListener("click", async () => {
  try {
    job = await api(`/api/jobs/${job.id}/cancel`, { method: "POST" });
    render(); refreshProjects(); clearTimeout(pollTimer); pollTimer = setTimeout(refresh, 2000);
  } catch (e) { $("#train-result").innerHTML = `<ul>${line("fail", e.message)}</ul>`; }
});
$("#try-btn").addEventListener("click", async () => {
  const btn = $("#try-btn"), note = $("#try-note"), player = $("#try-audio");
  const id = job.id;
  btn.disabled = true; note.textContent = "Speaking…";
  try {
    const r = await api(`/api/jobs/${job.id}/speak`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("#try-text").value }),
    });
    if (job?.id !== id) return;
    player.src = `/api/jobs/${id}/out/${r.file}?t=${Date.now()}`;
    player.hidden = false; note.textContent = ""; player.play().catch(() => {});
  } catch (e) { if (job?.id === id) note.textContent = e.message; }
  finally { btn.disabled = false; }
});
$("#delete-rec-btn").addEventListener("click", async () => {
  if (!confirm("Delete your recordings, the training clips and checkpoints from the server? The finished voice stays. This cannot be undone.")) return;
  const id = job.id;
  try {
    const updated = await api(`/api/jobs/${id}/recordings`, { method: "DELETE" });
    if (job?.id !== id) return;
    job = updated; render();
  } catch (e) { if (job?.id === id) $("#delete-rec-note").textContent = e.message; }
});
$("#yes-btn").addEventListener("click", () => approve(true));
$("#no-btn").addEventListener("click", () => approve(false));
$("#delete-link").addEventListener("click", async (e) => {
  e.preventDefault();
  if (!confirm("Delete the entire voice, including its recordings, preview, checkpoints and finished model from the server? This cannot be undone.")) return;
  const id = job.id;
  let r;
  try { r = await api(`/api/jobs/${id}`, { method: "DELETE" }); }
  catch (error) { alert(error.message); return; }
  if (r.engine_copy_left) alert(`Deleted from the server. Check the cloning app for a remaining copy named "${r.engine_copy_left}".`);
  if (job?.id !== id) { refreshProjects(); return; }
  localStorage.removeItem("c2p-job"); location.reload();
});

// A new voice starts on Clone, or on own recordings when no cloning app answers.
let cloneDown = false;
function defaultMode() {
  const how = document.querySelector(`input[name=mode][value="${cloneDown ? "own" : "clone"}"]`);
  if (how) how.checked = true;
  render();
}
// No cloning app answers: say so on the Clone choice.
function cloneOffline() {
  cloneDown = true;
  $("#clone-offline").hidden = false;
  if (!job) defaultMode();  // a voice already open keeps how it was made
}

// ---------- start ----------
(async () => {
  window.__script = await api("/api/script");
  $("#read-aloud").textContent = window.__script.read_aloud;
  document.querySelectorAll(".recorder").forEach(setupRecorder);
  const sc = window.__script;
  const est = await api("/api/estimate").catch(() => null);
  const where = est ? (est.device === "cpu" ? "the server's CPU" : "the server's GPU") : "the server";
  const rough = est && !est.measured ? " (initial estimate)" : "";
  window.__est = est;
  if (est && est.preview_seconds) $("#preview-time").textContent = `On ${where} this takes about ${dur(est.preview_seconds)}${rough}.`;
  renderTiers(null);
  if (est) {
    $("#estimate").innerHTML = `<p>Estimated time on ${where}${rough}</p><table class="est"><tr><th>Source</th><th>Cloning</th><th>Training</th></tr>` +
      est.tiers.map((t) => `<tr><td>${esc(t.label)} (${t.sentences} sentences)</td><td>about ${dur(t.clone_seconds)}</td><td>about ${dur(t.train_seconds)}</td></tr>`).join("") +
      `<tr><td>Own recordings (25 minutes of speech)</td><td>none</td><td>about ${dur(est.setup_seconds + est.train_seconds_per_speech_second * 1500)}</td></tr></table>`;
  }
  const m = sc.clone_model;
  if (m) $("#model-card").innerHTML = `Cloning model: <b>${esc(m.name)}</b> ` +
    `<span class="badge${m.personal_only !== false ? " warn" : ""}">${esc(m.licence)}</span>` +
    `<span class="badge">GPU ${esc(m.gpu)}</span>` +
    `<span class="badge">${m.closeness == null ? "similarity untested" : `${Math.round(m.closeness * 100)}% of baseline similarity in a 4-speaker test`}</span>`;
  $("#device-note").textContent = sc.device_note ||
    `Training runs on the server (${sc.device === "cpu" ? "CPU" : sc.device === "gpu" ? "GPU" : sc.device}).`;
  api("/api/health").then((h) => {
    if (!h.engine_status.ok) cloneOffline();
    $("#health").textContent = h.engine_status.ok ? `Clone engine: ${h.engine_status.detail}` : "Clone engine offline";
  })
    .catch(() => { $("#health").textContent = "Server offline"; });
  const saved = localStorage.getItem("c2p-job");
  if (saved) { try { job = await api(`/api/jobs/${saved}`); } catch { localStorage.removeItem("c2p-job"); } }
  render(); refresh(); refreshProjects();
})();
