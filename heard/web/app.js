// Heard web client: record 16 kHz mono WAV, send to /api/transcribe, then send or ask.
const $ = (s) => document.querySelector(s);
const MAX_SECONDS = 30;
const state = { rec: null, history: [], last: null };

/* ---------- views ---------- */
function show(view) {
  for (const b of document.querySelectorAll("nav button")) b.setAttribute("aria-selected", String(b.dataset.view === view));
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== view;
  if (view === "verify") loadVerify();
}
for (const b of document.querySelectorAll("nav button")) b.addEventListener("click", () => show(b.dataset.view));

/* ---------- audio ---------- */
export function encodeWav(samples, rate = 16000) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function to16k(chunks, rate) {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const all = new Float32Array(n);
  let o = 0;
  for (const c of chunks) { all.set(c, o); o += c.length; }
  if (rate === 16000) return all;
  const off = new OfflineAudioContext(1, Math.ceil((n * 16000) / rate), 16000);
  const src = off.createBufferSource();
  src.buffer = off.createBuffer(1, n, rate);
  src.buffer.copyToChannel(all, 0);
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

async function startRec() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  const ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  const node = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  node.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(node); node.connect(ctx.destination);
  const timer = setTimeout(() => stopRec(), MAX_SECONDS * 1000);
  state.rec = { stream, ctx, node, chunks, timer };
}

async function stopRec() {
  const r = state.rec;
  if (!r) return null;
  state.rec = null;
  clearTimeout(r.timer);
  r.node.disconnect();
  r.stream.getTracks().forEach((t) => t.stop());
  const rate = r.ctx.sampleRate;
  await r.ctx.close();
  return encodeWav(await to16k(r.chunks, rate));
}

/* ---------- talk ---------- */
const mic = $("#mic"), micLabel = $("#mic-label"), status = $("#status"), result = $("#result");

function setMic(s, label) { mic.dataset.state = s; micLabel.textContent = label; }

mic.addEventListener("click", async () => {
  if (mic.dataset.state === "working") return;
  if (!state.rec) {
    try {
      await startRec();
      result.replaceChildren();
      setMic("listening", "Listening. Tap to stop");
      status.textContent = "Speak now. Tap again when you finish.";
    } catch {
      status.textContent = "Microphone access is off. Allow it in your browser settings, then tap again.";
    }
    return;
  }
  setMic("working", "Working");
  await recognize(stopRec());
});

async function recognize(wavPromise) {
  setMic("working", "Working");
  status.textContent = "Checking what you said.";
  try {
    const fd = new FormData();
    fd.append("audio", await wavPromise, "clip.wav");
    const res = await fetch("/api/transcribe", { method: "POST", body: fd });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || "Recognition failed.");
    body.decision === "send" ? sent(body.id, body.text) : ask(body);
    return body;
  } catch (e) {
    status.textContent = `${e.message} Tap to try again.`;
    return null;
  } finally {
    setMic("idle", "Tap to talk");
  }
}

function feedback(id, action, text = null) {
  fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id, action, text }) }).catch(() => {});
}

function sent(id, text) {
  const card = $("#tpl-sent").content.firstElementChild.cloneNode(true);
  card.querySelector(".said").textContent = text;
  card.querySelector('[data-act="partner"]').onclick = () => show("partner");
  card.querySelector('[data-act="undo"]').onclick = () => {
    feedback(id, "undo", text);
    state.history = state.history.filter((h) => h.id !== id);
    renderHistory();
    result.replaceChildren();
    status.textContent = "Removed. Tap to talk when you are ready.";
  };
  result.replaceChildren(card);
  state.history.unshift({ id, text });
  renderHistory();
  status.textContent = "Sent.";
  if ($("#speak").checked) speak(text);
}

function ask(body) {
  const card = $("#tpl-ask").content.firstElementChild.cloneNode(true);
  const box = card.querySelector(".choices");
  for (const c of body.choices) {
    const b = document.createElement("button");
    b.className = "choice";
    b.textContent = c;
    b.onclick = () => { feedback(body.id, "chosen", c); sent(body.id, c); };
    box.append(b);
  }
  card.querySelector('[data-act="retry"]').onclick = () => {
    feedback(body.id, "retry");
    result.replaceChildren();
    status.textContent = "Tap to talk and say it again.";
    mic.focus();
  };
  result.replaceChildren(card);
  status.textContent = "Not sure, so nothing was sent. Pick what you said.";
  box.querySelector("button")?.focus();
}

function renderHistory() {
  const ol = $("#history");
  ol.replaceChildren(...(state.history.length
    ? state.history.map((h) => Object.assign(document.createElement("li"), { textContent: h.text }))
    : [Object.assign(document.createElement("li"), { className: "empty", textContent: "Nothing sent yet." })]));
  $("#partner-text").textContent = state.history[0]?.text ?? "Nothing sent yet.";
}

function speak(text) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

$("#flip").onclick = () => $("#partner-text").classList.toggle("flipped");
$("#say").onclick = () => state.history[0] && speak(state.history[0].text);

/* ---------- verify ---------- */
const NAMES = { "zero-shot": "Whisper as is", base: "Adapted to other speakers", k10: "+ 10 of your sentences", k25: "+ 25 of your sentences", k50: "+ 50 of your sentences" };
const pct = (x) => (x == null || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(x > 0 && x < 0.01 ? 2 : 1)}%`);

async function loadVerify() {
  const data = await fetch("/api/verify").then((r) => r.json()).catch(() => ({}));
  const conds = data.conditions || (data.zero_shot?.["whisper-small"] ? { "zero-shot": data.zero_shot["whisper-small"].overall } : null);
  if (!conds) return;
  const plain = conds["zero-shot"] ?? conds.base;
  const bestKey = ["k50", "k25", "k10", "base", "zero-shot"].find((k) => conds[k]);
  const best = conds[bestKey];
  $("#verify-lead").innerHTML =
    `A standard recognizer sent the wrong sentence for <strong>${pct(plain.plain_wrong_message_rate)}</strong> of utterances. ` +
    `Heard (${NAMES[bestKey]}) sent a wrong sentence for <strong>${pct(best.heard_wrong_message_rate)}</strong>, ` +
    `and got the message across for <strong>${pct(best.heard_communication_success)}</strong>.`;
  const head = ["", "Wrong sentence sent, standard", "Wrong sentence sent, Heard", "Message got across", "Sent without asking", "Word error rate"];
  const rows = Object.entries(conds).map(([k, o]) =>
    [NAMES[k] ?? k, pct(o.plain_wrong_message_rate), pct(o.heard_wrong_message_rate), pct(o.heard_communication_success), pct(o.heard_coverage), pct(o.wer)]);
  const t = document.createElement("table");
  t.innerHTML = `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead>`;
  const tb = t.createTBody();
  for (const r of rows) tb.insertRow().innerHTML = r.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join("");
  const wrap = document.createElement("div");
  wrap.className = "scroll";
  wrap.append(t);
  $("#verify-table").replaceChildren(wrap);
}

/* ---------- demo clips (only when the server sets HEARD_DEMO_DIR) ---------- */
const saidNote = $("#demo-said");

async function loadDemo() {
  const { clips = [] } = await fetch("/api/demo").then((r) => r.json()).catch(() => ({}));
  if (!clips.length) return;
  const list = $("#demo .clips");
  clips.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "quiet";
    b.textContent = `Play clip ${i + 1}`;
    b.onclick = () => playClip(c);
    list.append(b);
  });
  $("#demo").hidden = false;
}

async function playClip(c) {
  if (state.rec || mic.dataset.state === "working") return;
  const blob = await fetch(`/api/demo/${encodeURIComponent(c.file)}`).then((r) => r.blob());
  result.replaceChildren();
  saidNote.textContent = "";
  setMic("working", "Playing");
  status.textContent = `Playing a held-out clip from speaker ${c.speaker}.`;
  const audio = new Audio(URL.createObjectURL(blob));
  const ended = new Promise((r) => { audio.onended = r; audio.onerror = r; });
  await audio.play().then(() => ended).catch(() => {});
  await recognize(Promise.resolve(blob));
  saidNote.textContent = `The speaker was reading: \u201c${c.said}\u201d`;
}

setMic("idle", "Tap to talk");
loadDemo();
