// TULISANKU web app: draw a few characters -> the server generates the rest -> font -> studio.
// The drawing pad is the same as on the collection page (collect/static/app.js): same size,
// guide line and pen width, so drawings look exactly like the handwriting we tested on.
const SIZE = 512;
const BASELINE = SIZE * 43 / 64;
const PEN = SIZE * 0.03;
// After the suggested letters, common letters first, so "Draw more" helps the most early on.
const ORDER_AFTER = "eaonsrtlhdcumbpfwyvjqxzBCDEFGHIJKLMNOPQSTUVWXYZ012345689i";
// Design sliders: [key, label, step, left hint, right hint, default]. Limits come from the server.
const SLIDERS = [
  ["weight", "Weight", 0.25, "thinner", "bolder", 0],
  ["slant", "Slant", 1, "lean left", "lean right", 0],
  ["spacing", "Spacing", 0.05, "tighter", "looser", 1],
  ["smooth", "Smoothness", 0.1, "natural", "smoother", 1],
  ["bounce", "Bounce", 0.05, "steady", "bouncy", 0],
  ["strength", "Style strength (AI)", 0.05, "plainer", "more you", 1],
];
const WATERFALL = [12, 16, 24, 36, 48, 72];

const $ = (id) => document.getElementById(id);
const pad = $("pad");
let config, order = [], current = "", strokes = [], stroke = null;
const drawn = {};                     // char -> PNG data URL
// The studio: what the font is built from, sent with every rebuild.
let session = null, drawnFlags = {}, font = null, face = null, versions = {};
let choice = { default: "gan", picks: {}, strength: 1, design: {} };
let rebuildTimer = null, rebuildTicket = 0, versionsTicket = 0, auditTicket = 0, pickerChar = null;
let flagged = {};                      // char -> reason, from the last quality check
let edited = new Set();                // characters whose outline the person edited

// How ready a set of letters is: at least config.min_letters; more letters and a capital help.
function readiness(chars) {
  const n = chars.length, hasCapital = chars.some((c) => /[A-Z]/.test(c));
  const ready = n >= config.min_letters;
  let hint;
  if (!ready) hint = "Draw at least one character to generate your font.";
  else if (n < config.good_letters) hint = `Ready! ${config.good_letters - n} more letter${config.good_letters - n === 1 ? "" : "s"} would make the font closer to your handwriting.`;
  else hint = "Ready! Drawing more letters makes the font even closer to your handwriting.";
  if (ready && !hasCapital) hint += " No capital yet: the font's size will be estimated (a capital makes it exact).";
  return { ready, hint };
}

function describe(c) {
  if (/[0-9]/.test(c)) return "digit";
  return c === c.toUpperCase() ? "uppercase" : "lowercase";
}

function paint(target, withGuide) {
  const g = target.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, SIZE, SIZE);
  if (withGuide) {
    g.strokeStyle = "#9ec5f0"; g.lineWidth = 3;
    g.beginPath(); g.moveTo(SIZE * 0.05, BASELINE); g.lineTo(SIZE * 0.95, BASELINE); g.stroke();
  }
  g.strokeStyle = "#000"; g.lineWidth = PEN; g.lineCap = "round"; g.lineJoin = "round";
  for (const s of strokes) {
    g.beginPath(); g.moveTo(s[0].x, s[0].y);
    for (const p of s.slice(1)) g.lineTo(p.x, p.y);
    if (s.length === 1) g.lineTo(s[0].x + 0.1, s[0].y);   // a single tap makes a dot
    g.stroke();
  }
}

function toPng() {                    // what is sent: black strokes on white, no guide line
  const off = document.createElement("canvas");
  off.width = off.height = SIZE;
  paint(off, false);
  return off.toDataURL("image/png");
}

function point(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * SIZE / r.width, y: (e.clientY - r.top) * SIZE / r.height };
}
pad.addEventListener("pointerdown", (e) => {
  pad.setPointerCapture(e.pointerId);
  stroke = [point(e)]; strokes.push(stroke); paint(pad, true);
});
pad.addEventListener("pointermove", (e) => { if (stroke) { stroke.push(point(e)); paint(pad, true); } });
for (const ev of ["pointerup", "pointercancel"]) pad.addEventListener(ev, () => { stroke = null; });

function showOnly(id) {
  for (const s of ["intro", "draw", "upload", "review", "working", "result"]) $(s).hidden = s !== id;
  $("error").hidden = true;
  window.scrollTo(0, 0);
}

function working(title, note) {
  $("working-title").textContent = title;
  $("working-note").textContent = note;
  showOnly("working");
}

function fail(message) { $("error").textContent = message; $("error").hidden = false; }

async function api(url, body) {
  const res = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "the server could not make the font");
  return data;
}

function ask(c) {                     // put character c on the pad
  current = c; strokes = [];
  $("char").textContent = c;
  $("hint").textContent = `${describe(c)} ${c}`;
  $("status").textContent = drawn[c] ? "Drawing it again replaces your earlier version." : "";
  paint(pad, true);
  updateCount();
}

function nextUndrawn() {
  const start = order.indexOf(current);
  for (let i = 1; i <= order.length; i++) {
    const c = order[(start + i) % order.length];
    if (!drawn[c]) return c;
  }
  return null;                        // everything drawn
}

function updateCount() {
  const n = Object.keys(drawn).length;
  $("count").textContent = `${n} of ${config.chars.length} drawn`;
  const { ready, hint } = readiness(Object.keys(drawn));
  $("generate").disabled = !ready;
  $("generate-hint").textContent = hint;
  $("strip").replaceChildren(...Object.entries(drawn).map(([c, png]) => {
    const img = document.createElement("img");
    img.src = png; img.alt = c; img.title = `Redraw ${c}`;
    img.onclick = () => ask(c);
    return img;
  }));
}

$("next").onclick = () => {
  if (!strokes.length) { $("status").textContent = "Please draw the character first."; return; }
  drawn[current] = toPng();
  const c = nextUndrawn();
  if (c) ask(c); else { updateCount(); $("status").textContent = "You drew every character!"; }
};
$("skip").onclick = () => { const c = nextUndrawn(); if (c) ask(c); };
$("undo").onclick = () => { strokes.pop(); paint(pad, true); };
$("clear").onclick = () => { strokes = []; paint(pad, true); };

$("start").onclick = () => { showOnly("draw"); ask(order[0]); };

$("generate").onclick = () => generateFont("draw");

async function generateFont(backTo) {  // send the letters in `drawn`; on failure go back to `backTo`
  working("Learning your handwriting…", "The AI reads your style from your letters and writes the rest.");
  try {
    const data = await api("/api/generate", { name: $("name").value, glyphs: drawn });
    session = data.session; drawnFlags = data.drawn;
    choice.default = "gan"; choice.picks = {};       // new letters -> new versions; design and strength stay
    versions = {}; flagged = {}; edited = new Set(); closeEditor();
    renderSaw(data.saw);
    $("audit-text").textContent = "The quality check runs once the versions are ready…";
    await applyFont(data.font);
    renderVersions();
    showOnly("result");
    showTab("studio");
    loadVersions();
    const designed = Object.entries(choice.design).some(([k, v]) => v !== SLIDERS.find((s) => s[0] === k)[5]);
    if (designed || choice.strength !== 1) scheduleRebuild(0);   // keep the slider settings from before
  } catch (e) {
    showOnly(backTo);
    fail(`Could not make your font: ${e.message}`);
  }
}

// ---------- letters from a photo ----------

let scanned = [], photoData = null;

function photoMode() { return document.querySelector("input[name=mode]:checked").value; }
for (const radio of document.querySelectorAll("input[name=mode]")) {
  radio.onchange = () => { $("text-field").hidden = photoMode() !== "free"; };
}

async function shrink(file) {         // at most 2000 px: plenty to read letters, and a small upload
  const bitmap = await createImageBitmap(file);   // also turns the photo the right way up
  const s = Math.min(1, 2000 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * s); canvas.height = Math.round(bitmap.height * s);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

$("upload-start").onclick = () => { showOnly("upload"); };
$("upload-back").onclick = () => showOnly("intro");
$("photo").onchange = async () => {
  const file = $("photo").files[0];
  if (!file) return;
  try {
    photoData = await shrink(file);
    $("photo-preview").src = photoData; $("photo-preview").hidden = false;
    $("photo-label").textContent = "Choose another photo";
    $("scan").disabled = false;
    $("error").hidden = true;
  } catch {
    photoData = null; $("scan").disabled = true;
    fail("This photo could not be opened - please use a JPEG or PNG photo.");
  }
};

$("scan").onclick = async () => {
  working("Reading your letters…", photoMode() === "sheet"
    ? "Finding the corner squares, straightening the page and cutting out every box."
    : "Finding each letter on the paper and recognising which character it is.");
  try {
    const data = await api("/api/scan", { image: photoData, mode: photoMode(), text: $("photo-text").value });
    scanned = data.letters;
    $("overview").src = data.overview;
    $("review-summary").textContent = data.summary;
    renderLetters();
    showOnly("review");
  } catch (e) {
    showOnly("upload");
    fail(`Could not read your letters: ${e.message}`);
  }
};

function useLetter(item, on) {        // one letter per character: using this one drops the others
  item.use = on;
  if (on) for (const other of scanned) if (other !== item && other.char === item.char) other.use = false;
}

function renderLetters() {
  const valid = (c) => config.chars.includes(c);
  $("letters").replaceChildren(...scanned.map((item) => {
    const tile = document.createElement("div");
    tile.className = `letter${item.confidence < 0.6 ? " unsure" : ""}${item.use ? "" : " off"}${valid(item.char) ? "" : " invalid"}`;
    const img = document.createElement("img");
    img.src = item.png; img.alt = `letter ${item.id + 1}`;
    const input = document.createElement("input");
    input.className = "label"; input.maxLength = 1; input.value = item.char;
    input.setAttribute("aria-label", `Character for letter ${item.id + 1}`);
    input.oninput = () => { item.char = input.value; if (valid(item.char)) useLetter(item, true); renderLetters(); };
    const guesses = document.createElement("div");
    guesses.className = "guesses";
    for (const [c, p] of item.top3.length > 1 ? item.top3 : []) {
      const b = document.createElement("button");
      b.textContent = c; b.title = `${Math.round(p * 100)}% sure`;
      b.className = c === item.char ? "on" : "";
      b.onclick = () => { item.char = c; useLetter(item, true); renderLetters(); };
      guesses.append(b);
    }
    const use = document.createElement("label");
    use.className = "use";
    const box = document.createElement("input");
    box.type = "checkbox"; box.checked = item.use;
    box.onchange = () => { useLetter(item, box.checked); renderLetters(); };
    use.append(box, " use");
    tile.append(img, input, guesses, use);
    return tile;
  }));
  $("overview-boxes").replaceChildren(...scanned.map((item) => {
    const b = document.createElement("div");
    b.className = `obox${item.use ? "" : " off"}${item.confidence < 0.6 ? " unsure" : ""}`;
    const [x, y, w, h] = item.box;
    Object.assign(b.style, { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` });
    b.dataset.label = item.char;
    return b;
  }));
  const used = scanned.filter((s) => s.use && valid(s.char));
  const { ready, hint } = readiness(used.map((s) => s.char));
  $("review-generate").disabled = !ready;
  $("review-hint").textContent = ready ? `${used.length} different character${used.length === 1 ? "" : "s"} will be used. ${hint.replace(/^Ready! /, "")}` : hint;
}

function takeScanned() {              // the checked letters become the person's letters
  for (const c of Object.keys(drawn)) delete drawn[c];
  for (const s of scanned) if (s.use && config.chars.includes(s.char)) drawn[s.char] = s.png;
}
$("review-generate").onclick = () => { takeScanned(); generateFont("review"); };
$("review-draw").onclick = () => { takeScanned(); showOnly("draw"); ask(nextUndrawn() || order[0]); };

// ---------- the studio ----------

async function applyFont(next) {
  const family = `Tulisanku-${next.id}`;
  const nextFace = new FontFace(family, `url(/api/font/${next.id}.ttf)`);
  await nextFace.load();               // the browser uses the generated .ttf directly
  document.fonts.add(nextFace);
  if (face) document.fonts.delete(face);
  face = nextFace; font = next;
  document.documentElement.style.setProperty("--user-font", `"${family}"`);
  $("family").value = next.family;
  $("family-again").textContent = next.family;
  $("spec-name").textContent = next.family;
  const n = Object.values(drawnFlags).filter(Boolean).length;
  $("spec-meta").textContent = `Made with TULISANKU from ${n} handwritten character${n === 1 ? "" : "s"} · SIL Open Font License 1.1`;
  $("download").href = `/api/font/${next.id}.ttf?download=1`;
  $("download-woff2").href = `/api/font/${next.id}.woff2?download=1`;
  renderGrid();
}

function renderGrid() {
  $("grid").replaceChildren(...config.chars.split("").map((c) => {
    const tile = document.createElement("button");
    const ai = !drawnFlags[c];
    const picked = choice.picks[c] && choice.picks[c] !== choice.default;
    tile.className = `tile${ai ? " ai" : ""}${picked ? " picked" : ""}${c === pickerChar ? " open" : ""}`
      + `${flagged[c] ? " flag" : ""}${edited.has(c) ? " edited" : ""}`;
    tile.title = ai ? `${c} (written by AI)${flagged[c] ? `, ${flagged[c]}` : ""} - tap to choose a version, edit or draw it`
      : `${c} (drawn by you) - tap to edit or redraw it`;
    const img = document.createElement("img");
    img.src = font.glyphs[c]; img.alt = c;
    tile.append(img);
    tile.onclick = () => openPicker(c);
    return tile;
  }));
}

function versionLabel(v) { return `${v.label} · ${v.model}`; }

function renderVersions() {
  const list = config.versions;
  $("versions").replaceChildren(...list.map((v) => {
    const card = document.createElement("button");
    card.className = `version${v.name === choice.default ? " selected" : ""}`;
    card.setAttribute("aria-pressed", v.name === choice.default);
    const loaded = versions[v.name];
    if (loaded) {
      const img = document.createElement("img");
      img.src = loaded.preview; img.alt = `${v.label} preview`;
      card.append(img);
    } else {
      const ph = document.createElement("span");
      ph.className = "placeholder"; ph.textContent = "…";
      card.append(ph);
    }
    const label = document.createElement("span");
    label.textContent = versionLabel(v);
    card.append(label);
    card.onclick = () => {
      choice.default = v.name; choice.picks = {};
      renderVersions(); closePicker(); scheduleRebuild(0); runAudit();
    };
    return card;
  }));
}

async function loadVersions() {   // one version at a time: each appears as soon as it is ready
  if (config.versions.length < 2) { $("versions-status").textContent = ""; return; }
  const ticket = ++versionsTicket;
  versions = {};
  renderVersions();
  for (const v of config.versions) {
    $("versions-status").textContent = `making ${v.label} (${v.model})…`;
    try {
      const data = await api(`/api/session/${session}/versions`, { strength: choice.strength, only: [v.name] });
      if (ticket !== versionsTicket) return;     // the letters or the style strength changed meanwhile
      Object.assign(versions, data.versions);
      renderVersions();
      if (pickerChar) openPicker(pickerChar);
    } catch (e) {
      if (ticket === versionsTicket) $("versions-status").textContent = `(${e.message})`;
      return;
    }
  }
  $("versions-status").textContent = "";
  runAudit();
}

// ---------- quality check: the AI reads back every letter it wrote ----------

async function runAudit() {
  if (!session) return;
  const ticket = ++auditTicket;
  $("audit-text").textContent = "Checking every letter the AI wrote…";
  $("audit-again").disabled = true;
  try {
    const sent = JSON.stringify(choice.picks) + choice.default;
    const data = await api(`/api/session/${session}/audit`, { ...choice });
    if (ticket !== auditTicket) return;
    $("audit-again").disabled = false;
    if (JSON.stringify(choice.picks) + choice.default !== sent) return;   // the person changed something meanwhile
    flagged = Object.fromEntries(data.flagged.map((f) => [f.char, f.reason]));
    const parts = [document.createTextNode(`Checked all ${data.checked} letters the AI wrote. `)];
    const charButton = (c, text) => {
      const b = document.createElement("button");
      b.className = "linkish"; b.textContent = text; b.onclick = () => openPicker(c);
      return b;
    };
    if (data.fixed.length) {
      parts.push(document.createTextNode(`Swapped ${data.fixed.length} for a clearer version: `));
      data.fixed.forEach((f, i) => parts.push(charButton(f.char, f.char), document.createTextNode(i < data.fixed.length - 1 ? ", " : ". ")));
    }
    if (data.flagged.length) {
      parts.push(document.createTextNode("Still hard to read: "));
      data.flagged.forEach((f, i) => parts.push(charButton(f.char, `${f.char} (${f.reason})`),
        document.createTextNode(i < data.flagged.length - 1 ? ", " : " - tap one to pick another version or draw it.")));
    }
    if (!data.fixed.length && !data.flagged.length) parts.push(document.createTextNode("✓ Every letter reads correctly."));
    $("audit-text").replaceChildren(...parts);
    if (data.fixed.length) { choice.picks = data.picks; scheduleRebuild(0); } else renderGrid();
  } catch (e) {
    if (ticket === auditTicket) { $("audit-again").disabled = false; $("audit-text").textContent = `Quality check failed: ${e.message}`; }
  }
}
$("audit-again").onclick = runAudit;

// ---------- what the AI saw ----------

function renderSaw(saw) {
  $("traits").replaceChildren(...saw.traits.map((t) => {
    const row = document.createElement("div");
    row.className = "trait";
    row.innerHTML = `<span class="trait-label"></span><strong></strong><span class="note"></span>`;
    row.children[0].textContent = t.label;
    row.children[1].textContent = t.words;
    row.children[2].textContent = t.compared || (t.letters < 3 ? `from ${t.letters} letter${t.letters === 1 ? "" : "s"}` : "");
    if (t.percentile !== undefined) row.title = `${t.percentile}% of NIST writers have a lower value`;
    return row;
  }));
  $("nearest").hidden = !saw.nearest;
  if (saw.nearest) {
    $("nearest-name").textContent = saw.nearest.name;
    $("nearest-preview").src = saw.nearest.preview;
    $("nearest-preview").alt = `${saw.nearest.name} preview`;
  }
  $("size-note").hidden = !saw.size_estimated;
}

function openPicker(c) {
  pickerChar = c;
  closeEditor();
  const ai = !drawnFlags[c];
  $("picker-text").replaceChildren(document.createTextNode(ai ? "Choose a version of " : "You drew "),
    Object.assign(document.createElement("strong"), { textContent: c }),
    document.createTextNode(ai ? ", edit its shape, or draw it yourself." : ". Edit its shape or draw it again."));
  $("picker-draw").textContent = ai ? "Draw it myself" : "Redraw";
  const options = ai ? config.versions.filter((v) => versions[v.name]) : [];
  $("picker-options").replaceChildren(...(!ai ? [] : options.length ? options.map((v) => {
    const b = document.createElement("button");
    const using = (choice.picks[c] || choice.default) === v.name;
    b.className = `option${using ? " selected" : ""}`;
    b.title = versionLabel(v);
    const img = document.createElement("img");
    img.src = versions[v.name].glyphs[c]; img.alt = `${c}, ${v.label}`;
    const label = document.createElement("span");
    label.textContent = v.label.replace("Version ", "");
    b.append(img, label);
    b.onclick = async () => {
      if (v.name === choice.default) delete choice.picks[c]; else choice.picks[c] = v.name;
      delete flagged[c];               // the person chose: "Check again" re-checks it
      if (edited.has(c)) {             // a version replaces the hand-edited outline
        edited = new Set((await api(`/api/session/${session}/edit`, { char: c, contours: null })).edited);
      }
      openPicker(c); scheduleRebuild(0);
    };
    return b;
  }) : [Object.assign(document.createElement("p"), { className: "note", textContent: "Versions are still being made…" })]));
  $("picker").hidden = false;
  renderGrid();
  $("picker").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function closePicker() { pickerChar = null; $("picker").hidden = true; if (font) renderGrid(); }
$("picker-close").onclick = closePicker;
$("picker-draw").onclick = () => { const c = pickerChar; closePicker(); showOnly("draw"); ask(c); };
$("picker-edit").onclick = () => openEditor(pickerChar);

// ---------- glyph editor: drag the outline's points ----------

const SVG_NS = "http://www.w3.org/2000/svg";
let editorChar = null, editorContours = [], dragging = null;

async function openEditor(c) {
  try {
    const data = await api(`/api/session/${session}/outline`, { ...choice, char: c });
    editorChar = c;
    editorContours = data.contours;
    $("editor-char").textContent = c;
    $("editor-reset").disabled = !data.edited;
    $("picker").hidden = true;
    $("editor").hidden = false;
    drawEditor();
    $("editor").scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (e) { fail(`Could not open the editor: ${e.message}`); }
}

function closeEditor() { editorChar = null; dragging = null; $("editor").hidden = true; }

// The font stores every contour as TrueType "off-curve" points; the renderer draws a smooth curve
// through the midpoints between them. Drawing the same here shows exactly what the font will show.
function contourPath(p) {
  const n = p.length, mid = (a, b) => `${(a[0] + b[0]) / 2} ${(a[1] + b[1]) / 2}`;
  let d = `M${mid(p[n - 1], p[0])}`;
  for (let i = 0; i < n; i++) d += ` Q${p[i][0]} ${p[i][1]} ${mid(p[i], p[(i + 1) % n])}`;
  return `${d}Z`;
}

function drawEditor() {
  const shape = document.createElementNS(SVG_NS, "path");
  shape.setAttribute("d", editorContours.map(contourPath).join(" "));
  shape.setAttribute("class", "shape");
  const items = [shape];
  editorContours.forEach((contour, ci) => contour.forEach(([x, y], pi) => {
    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", 13);
    dot.setAttribute("class", "pt");
    dot.addEventListener("pointerdown", (e) => {
      e.preventDefault(); dragging = [ci, pi]; $("editor-svg").setPointerCapture(e.pointerId);
    });
    dot.addEventListener("dblclick", () => { if (contour.length > 3) { contour.splice(pi, 1); drawEditor(); } });
    items.push(dot);
  }));
  $("editor-shape").replaceChildren(...items);
}

$("editor-svg").addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const pt = $("editor-svg").createSVGPoint();
  pt.x = e.clientX; pt.y = e.clientY;
  const q = pt.matrixTransform($("editor-shape").getScreenCTM().inverse());  // screen -> font units
  editorContours[dragging[0]][dragging[1]] = [Math.round(q.x), Math.round(q.y)];
  drawEditor();
});
for (const ev of ["pointerup", "pointercancel"]) $("editor-svg").addEventListener(ev, () => { dragging = null; });

$("editor-save").onclick = async () => {
  try {
    const c = editorChar;
    edited = new Set((await api(`/api/session/${session}/edit`, { char: c, contours: editorContours })).edited);
    delete flagged[c];
    closeEditor(); scheduleRebuild(0);
  } catch (e) { fail(`Could not save the letter: ${e.message}`); }
};
$("editor-reset").onclick = async () => {
  const c = editorChar;
  edited = new Set((await api(`/api/session/${session}/edit`, { char: c, contours: null })).edited);
  closeEditor(); scheduleRebuild(0);
};
$("editor-cancel").onclick = closeEditor;

function scheduleRebuild(delay = 250) {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(rebuild, delay);
}

async function rebuild() {
  if (!session) return;
  const ticket = ++rebuildTicket;
  $("updating").textContent = "Updating your font…";
  try {
    const data = await api(`/api/session/${session}/font`, { ...choice, name: $("family").value });
    if (ticket !== rebuildTicket) return;        // a newer change is already on its way
    edited = new Set(data.edited || []);
    await applyFont(data.font);
    if (pickerChar) openPicker(pickerChar);
    $("updating").textContent = "";
  } catch (e) {
    if (ticket === rebuildTicket) { $("updating").textContent = ""; fail(`Could not update your font: ${e.message}`); }
  }
}

function buildSliders() {
  const rows = SLIDERS.filter(([key]) => key === "strength" ? config.strength : config.design[key]).map(
    ([key, label, step, left, right, value]) => {
      const [min, max] = key === "strength" ? config.strength : config.design[key];
      const row = document.createElement("label");
      row.className = "slider";
      row.innerHTML = `<span class="slider-name">${label} <output></output></span>
        <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-key="${key}" data-default="${value}">
        <span class="hints"><span>${left}</span><span>${right}</span></span>`;
      const input = row.querySelector("input"), out = row.querySelector("output");
      const show = () => { out.textContent = key === "slant" ? `${input.value}°` : input.value; };
      input.oninput = () => {
        show();
        if (key === "strength") { choice.strength = Number(input.value); }
        else choice.design[key] = Number(input.value);
        scheduleRebuild();
        if (key === "strength") { clearTimeout(input.versionsTimer); input.versionsTimer = setTimeout(loadVersions, 600); }
      };
      show();
      return row;
    });
  $("design").replaceChildren(...rows);
}

$("reset-design").onclick = () => {   // the input events rebuild the font (and the versions if needed)
  for (const input of $("design").querySelectorAll("input")) {
    if (input.value === input.dataset.default) continue;
    input.value = input.dataset.default;
    input.dispatchEvent(new Event("input"));
  }
};

$("family").onchange = () => scheduleRebuild(0);
$("size").oninput = () => { $("sample").style.fontSize = `${$("size").value}px`; };
$("more").onclick = () => { showOnly("draw"); ask(nextUndrawn() || order[0]); };
$("restart").onclick = () => {
  for (const c of Object.keys(drawn)) delete drawn[c];
  session = null; closePicker();
  showOnly("intro");
};

// ---------- specimen ----------

function showTab(name) {
  for (const t of ["studio", "specimen"]) {
    $(`tab-${t}`).setAttribute("aria-selected", t === name);
    $(`panel-${t}`).hidden = t !== name;
  }
}
$("tab-studio").onclick = () => showTab("studio");
$("tab-specimen").onclick = () => showTab("specimen");

function buildWaterfall() {
  $("spec-waterfall").replaceChildren(...WATERFALL.map((px) => {
    const line = document.createElement("div");
    line.className = "waterfall-line";
    line.innerHTML = `<span class="spec-size">${px}</span><span class="in-font" style="font-size:${px}px">The quick brown fox jumps over the lazy dog</span>`;
    return line;
  }));
}

$("theme").onclick = () => {
  const dark = $("specimen").classList.toggle("dark");
  $("theme").textContent = dark ? "Light background" : "Dark background";
};

$("save-specimen").onclick = () => {   // draw the specimen on a canvas with the generated font
  const dark = $("specimen").classList.contains("dark");
  const family = getComputedStyle(document.documentElement).getPropertyValue("--user-font").trim();
  const W = 1600, pad0 = 80, canvas = document.createElement("canvas");
  const lines = [
    [$("family").value, 120], ["ABCDEFGHIJKLMNOPQRSTUVWXYZ", 64], ["abcdefghijklmnopqrstuvwxyz", 64],
    ["0123456789 .,:;-'", 64], ["Sphinx of black quartz, judge my vow.", 52],
    ["Muharjo seorang xenofobia universal yang takut pada", 44], ["warga jazirah, contohnya Qatar.", 44],
  ];
  canvas.width = W; canvas.height = pad0 * 2 + lines.reduce((h, [, px]) => h + px * 1.35, 0) + 40;
  const g = canvas.getContext("2d");
  g.fillStyle = dark ? "#16161a" : "#fff"; g.fillRect(0, 0, W, canvas.height);
  g.fillStyle = dark ? "#f2f2f4" : "#1d1d1f"; g.textBaseline = "alphabetic";
  let y = pad0;
  for (const [text, px] of lines) { y += px * 1.1; g.font = `${px}px ${family}`; g.fillText(text, pad0, y); y += px * 0.25; }
  g.font = "24px system-ui, sans-serif"; g.fillStyle = dark ? "#9a9aa0" : "#6e6e73";
  g.fillText($("spec-meta").textContent, pad0, canvas.height - pad0 / 2);
  canvas.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${($("family").value || "My Handwriting").replace(/ /g, "_")}_specimen.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
};

(async () => {
  config = await (await fetch("/api/config")).json();
  const rest = ORDER_AFTER.split("").filter((c) => !config.suggested.includes(c));
  order = [...config.suggested, ...rest, ...config.chars.split("").filter((c) => !config.suggested.includes(c) && !rest.includes(c))];
  $("sample").style.fontSize = `${$("size").value}px`;
  buildSliders();
  buildWaterfall();
})();
