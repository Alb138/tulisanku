// The studio: your font on the notebook page, the pen sliders, the AI's versions, the letters
// (quality check, picking versions per letter, reshaping outlines) and the specimen page.
import { $, api, fail, getJSON, show } from "./api.js";
import { NotebookPreview } from "./preview.js";

// [key, label, step, left end, right end, default, when it shows]: "live" moves the preview while
// dragging (exactly), "approx" approximately until the rebuilt font arrives, "later" on release.
const PEN = [
  ["weight", "Weight", 0.25, "thinner", "bolder", 0, "approx"],
  ["slant", "Slant", 1, "leans left", "leans right", 0, "live"],
  ["spacing", "Spacing", 0.05, "tighter", "looser", 1, "live"],
  ["bounce", "Bounce", 0.05, "on the line", "bouncy", 0, "live"],
  ["smooth", "Smoothness", 0.1, "natural", "smoother", 1, "later"],
  ["strength", "Your style", 0.05, "plainer", "more like you", 1, "later"],
];
const WATERFALL = [14, 18, 24, 32, 44];
const SVG = "http://www.w3.org/2000/svg";

let config = null, onNew = null;
let session = null, drawnFlags = {}, font = null, face = null;
let versions = {}, pending = [], failed = [], versionsTicket = 0, pollTimer = 0, auditDone = false;
let choice = { default: "gan", picks: {}, strength: 1, design: {} };
let flagged = {}, edited = new Set(), pickerChar = null;
let rebuildTimer = 0, rebuildTicket = 0, auditTicket = 0;
let editorChar = null, editorContours = [], dragging = null;
const preview = new NotebookPreview($("preview"));

const status = (text) => { $("status").textContent = text; };
const label = (name) => config.versions.find((v) => v.name === name);

export function setupStudio(cfg, newSketch) {
  config = cfg;
  onNew = newSketch;
  buildPen();
  buildWaterfall();
  if (window.innerWidth < 600) $("size").value = 24;   // phones: smaller writing, so the page fits above the controls
  preview.set({ text: $("sample").value, size: Number($("size").value) });
}

export async function openStudio(data, family) {
  session = data.session;
  drawnFlags = data.drawn;
  choice = { default: "gan", picks: {}, strength: 1, design: {} };
  versions = {}; pending = config.versions.map((v) => v.name); failed = [];
  flagged = {}; edited = new Set(); pickerChar = null; auditDone = false;
  $("picker").hidden = true;
  for (const input of $("pen").querySelectorAll("input")) { input.value = input.dataset.default; input.dispatchEvent(new Event("input")); }
  clearer = data.clearer || null;   // full style left many AI letters hard to read: offer a plainer one
  updateClearer();
  preview.set({ slant: 0, spacing: 1, bounce: 0, weightDelta: 0 });
  renderSaw(data.saw);
  $("audit").textContent = "The quality check runs when all versions are ready.";
  await applyFont(data.font);
  $("family").value = family;
  show("studio");
  showTab("studio");
  renderVersions();
  restartVersions();
}

// ---------- the font ----------

async function applyFont(next) {
  font = next;
  const outlines = await getJSON(`/api/font/${next.id}/outlines`);
  preview.setOutlines(outlines);
  preview.set({ weightDelta: Number(choice.design.weight ?? 0) - outlines.built.weight });
  const family = `Tulisanku-${next.id}`;
  const nextFace = new FontFace(family, `url(/api/font/${next.id}.ttf)`);
  nextFace.load().then(() => {           // for the specimen and headings; the preview does not need it
    document.fonts.add(nextFace);
    if (face) document.fonts.delete(face);
    face = nextFace;
    document.documentElement.style.setProperty("--user-font", `"${family}"`);
  }).catch(() => {});
  $("family-again").textContent = next.family;
  $("spec-name").textContent = next.family;
  const n = Object.values(drawnFlags).filter(Boolean).length;
  $("spec-meta").textContent = `Made with TULISANKU from ${n} handwritten character${n === 1 ? "" : "s"}. SIL Open Font License 1.1.`;
  $("download").href = `/api/font/${next.id}.ttf?download=1`;
  $("download-woff2").href = `/api/font/${next.id}.woff2?download=1`;
  renderGrid();
}

function scheduleRebuild(delay = 200) {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(rebuild, delay);
}

async function rebuild() {
  if (!session) return;
  const ticket = ++rebuildTicket;
  status("Updating your font…");
  try {
    const data = await api(`/api/session/${session}/font`, { ...choice, name: $("family").value });
    if (ticket !== rebuildTicket) return;   // a newer change is on its way
    edited = new Set(data.edited || []);
    await applyFont(data.font);
    if (pickerChar) openPicker(pickerChar);
    if (ticket === rebuildTicket) status("");
  } catch (e) {
    if (ticket === rebuildTicket) { status(""); fail(`Your font could not be updated: ${e.message}`); }
  }
}

// ---------- the pen ----------

function buildPen() {
  const rows = PEN.filter(([key]) => (key === "strength" ? config.strength : config.design[key])).map(
    ([key, name, step, low, high, value, when]) => {
      const [min, max] = key === "strength" ? config.strength : config.design[key];
      const row = document.createElement("label");
      row.className = `slider${when === "later" ? " later" : ""}`;
      row.innerHTML = `<span class="name">${name}</span><output></output>
        <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-key="${key}" data-default="${value}">
        <span class="ends"><span>${low}</span><span>${high}</span></span>`;
      const input = row.querySelector("input"), out = row.querySelector("output");
      const shown = () => { out.textContent = key === "slant" ? `${input.value}°` : Number(input.value).toFixed(2).replace(/\.?0+$/, ""); };
      input.addEventListener("input", () => {
        shown();
        const v = Number(input.value);
        if (key === "strength") { choice.strength = v; return; }
        choice.design[key] = v;
        if (when === "live") preview.set({ [key]: v });
        if (key === "weight" && preview.data) preview.set({ weightDelta: v - preview.data.built.weight });
      });
      input.addEventListener("change", () => {   // let go: build the real font (and new versions for "Your style")
        if (key === "strength") { restartVersions(); updateClearer(); }
        scheduleRebuild();
      });
      shown();
      return row;
    });
  $("pen").replaceChildren(...rows);
}

$("reset-design").onclick = () => {
  let changed = false;
  for (const input of $("pen").querySelectorAll("input")) {
    if (input.value === input.dataset.default) continue;
    input.value = input.dataset.default;
    input.dispatchEvent(new Event("input"));
    changed = true;
    if (input.dataset.key === "strength") restartVersions();
  }
  updateClearer();
  if (changed) scheduleRebuild(0);
};

// ---------- a clearer style, offered when full style left many AI letters hard to read ----------

let clearer = null;   // {strength, hard, of} from the server (Studio.suggest_strength), or null

function updateClearer() {
  $("clearer").hidden = !clearer;
  if (!clearer) return;
  const applied = choice.strength <= clearer.strength;
  $("clearer-text").textContent = applied
    ? `"Your style" is at ${choice.strength}: the AI's letters read clearly. Slide it right for letters more like yours.`
    : `At full style, ${clearer.hard} of the ${clearer.of} letters the AI writes for you came out hard to read. `
      + `The quality check swaps in other versions where it can; a plainer style (${clearer.strength}) writes them `
      + "clearly, a little less like you.";
  $("clearer-apply").textContent = `Make the letters clearer (${clearer.strength})`;
  $("clearer-apply").hidden = applied;
}

$("clearer-apply").onclick = () => {
  const input = $("pen").querySelector('input[data-key="strength"]');
  input.value = clearer.strength;
  input.dispatchEvent(new Event("input"));
  input.dispatchEvent(new Event("change"));   // new versions at this strength, the font rebuilt
};
$("sample").addEventListener("input", () => preview.set({ text: $("sample").value }));
$("size").addEventListener("input", () => preview.set({ size: Number($("size").value) }));
$("family").addEventListener("change", () => scheduleRebuild(0));
$("new-sketch").onclick = () => { session = null; clearTimeout(pollTimer); versionsTicket++; onNew(); };

// ---------- versions: made in the background, shown as they arrive ----------

function restartVersions() {
  versionsTicket++;
  clearTimeout(pollTimer);
  versions = {}; pending = config.versions.map((v) => v.name); failed = []; auditDone = false;
  renderVersions();
  pollVersions();
}

async function pollVersions() {
  const ticket = versionsTicket;
  try {
    const data = await api(`/api/session/${session}/versions`, { strength: choice.strength, have: Object.keys(versions) });
    if (ticket !== versionsTicket) return;
    Object.assign(versions, data.versions);
    pending = data.pending; failed = data.failed;
    renderVersions();
    if (pickerChar) openPicker(pickerChar);
    if (pending.length) pollTimer = setTimeout(pollVersions, 2000);
    else if (!auditDone) { auditDone = true; runAudit(); }
  } catch (e) {
    if (ticket === versionsTicket) pollTimer = setTimeout(pollVersions, 4000);
  }
}

function renderVersions() {
  $("versions").replaceChildren(...config.versions.map((v) => {
    const ready = versions[v.name];
    const card = document.createElement("button");
    card.className = `version${v.name === choice.default ? " selected" : ""}${ready ? "" : " pending"}`;
    card.setAttribute("aria-pressed", v.name === choice.default);
    if (ready) {
      const img = document.createElement("img");
      img.src = ready.preview; img.alt = `${v.label} sample`;
      card.append(img);
      card.onclick = () => {
        choice.default = v.name; choice.picks = {};
        renderVersions(); scheduleRebuild(0); runAudit();
      };
    } else {
      card.disabled = true;
      const wait = document.createElement("span");
      wait.className = "wait";
      wait.textContent = failed.includes(v.name) ? "Could not be made" : "Writing…";
      card.append(wait);
    }
    const caption = document.createElement("span");
    caption.textContent = `${v.label} · ${v.model}`;
    card.append(caption);
    return card;
  }));
  const done = config.versions.length - pending.length;
  if (pending.length) status(`Writing more versions (${done} of ${config.versions.length} ready)…`);
  else if ($("status").textContent.startsWith("Writing more versions")) status("");
}

// ---------- letters ----------

function renderGrid() {
  $("grid").replaceChildren(...config.chars.split("").map((c) => {
    const tile = document.createElement("button");
    const ai = !drawnFlags[c];
    const picked = choice.picks[c] && choice.picks[c] !== choice.default;
    tile.className = `tile${ai ? " ai" : ""}${picked ? " picked" : ""}${c === pickerChar ? " open" : ""}`
      + `${flagged[c] ? " flag" : ""}${edited.has(c) ? " edited" : ""}`;
    tile.title = `${c}: ${ai ? "written by the AI" : "written by you"}${flagged[c] ? `, ${flagged[c]}` : ""}`;
    const img = document.createElement("img");
    img.src = font.glyphs[c]; img.alt = c;
    tile.append(img);
    tile.onclick = () => openPicker(c);
    return tile;
  }));
}

function openPicker(c) {
  pickerChar = c;
  const ai = !drawnFlags[c];
  const strong = Object.assign(document.createElement("strong"), { textContent: c });
  const options = ai ? config.versions.filter((v) => versions[v.name]) : [];
  const waiting = ai && pending.length ? " More versions are still being written: they appear here as they are ready." : "";
  $("picker-text").replaceChildren(document.createTextNode(ai ? "Choose a version of " : "You wrote "), strong,
    document.createTextNode((ai ? ", or reshape it." : ". You can reshape it.") + waiting));
  $("picker-options").replaceChildren(...options.map((v) => {
    const b = document.createElement("button");
    b.className = `option${(choice.picks[c] || choice.default) === v.name ? " selected" : ""}`;
    b.title = `${v.label} · ${v.model}`;
    const img = Object.assign(document.createElement("img"), { src: versions[v.name].glyphs[c], alt: `${c}, ${v.label}` });
    b.append(img, v.label.replace("Version ", ""));
    b.onclick = async () => {
      if (v.name === choice.default) delete choice.picks[c]; else choice.picks[c] = v.name;
      delete flagged[c];
      if (edited.has(c)) edited = new Set((await api(`/api/session/${session}/edit`, { char: c, contours: null })).edited);
      openPicker(c); scheduleRebuild(0);
    };
    return b;
  }));
  $("picker").hidden = false;
  renderGrid();
}

function closePicker() { pickerChar = null; $("picker").hidden = true; if (font) renderGrid(); }
$("picker-close").onclick = closePicker;
$("picker-edit").onclick = () => openEditor(pickerChar);

// ---------- quality check: the AI reads back every letter it wrote ----------

async function runAudit() {
  if (!session || pending.length) return;
  const ticket = ++auditTicket;
  $("audit").textContent = "Checking every letter the AI wrote…";
  try {
    const sent = JSON.stringify(choice.picks) + choice.default;
    const data = await api(`/api/session/${session}/audit`, { ...choice });
    if (ticket !== auditTicket || JSON.stringify(choice.picks) + choice.default !== sent) return;
    flagged = Object.fromEntries(data.flagged.map((f) => [f.char, f.reason]));
    const parts = [document.createTextNode(`Checked the ${data.checked} letters the AI wrote. `)];
    const letter = (c, text) => Object.assign(document.createElement("button"), { textContent: text, onclick: () => openPicker(c) });
    if (data.fixed.length) {
      parts.push(document.createTextNode(`Swapped ${data.fixed.length} for a version that reads better: `));
      data.fixed.forEach((f, i) => parts.push(letter(f.char, f.char), document.createTextNode(i < data.fixed.length - 1 ? ", " : ". ")));
    }
    if (data.flagged.length) {
      const mark = document.createElement("mark");
      mark.textContent = "Still hard to read:";
      parts.push(mark, document.createTextNode(" "));
      data.flagged.forEach((f, i) => parts.push(letter(f.char, `${f.char} (${f.reason})`),
        document.createTextNode(i < data.flagged.length - 1 ? ", " : ".")));
    }
    if (!data.fixed.length && !data.flagged.length) parts.push(document.createTextNode("Every letter reads correctly."));
    $("audit").replaceChildren(...parts);
    if (data.fixed.length) { choice.picks = data.picks; scheduleRebuild(0); } else renderGrid();
  } catch (e) {
    if (ticket === auditTicket) $("audit").textContent = `The quality check could not run: ${e.message}`;
  }
}

// ---------- what the AI saw ----------

function renderSaw(saw) {
  $("traits").replaceChildren(...saw.traits.map((t) => {
    const row = document.createElement("div");
    row.className = "trait";
    const name = Object.assign(document.createElement("span"), { textContent: t.label });
    const value = Object.assign(document.createElement("strong"), { textContent: t.words });
    const note = Object.assign(document.createElement("span"), {
      textContent: t.compared || (t.letters < 3 ? `from ${t.letters} letter${t.letters === 1 ? "" : "s"}` : ""),
    });
    row.append(name, value, note);
    return row;
  }));
  $("nearest").hidden = !saw.nearest;
  if (saw.nearest) {
    $("nearest-name").textContent = saw.nearest.name;
    $("nearest-preview").src = saw.nearest.preview;
    $("nearest-preview").alt = `${saw.nearest.name} sample`;
  }
  $("size-note").hidden = !saw.size_estimated;
}

// ---------- outline editor ----------

async function openEditor(c) {
  try {
    const data = await api(`/api/session/${session}/outline`, { ...choice, char: c });
    editorChar = c;
    editorContours = data.contours;
    $("editor-char").textContent = c;
    $("editor-reset").disabled = !data.edited;
    drawEditor();
    $("editor").showModal();
  } catch (e) { fail(`The editor could not open: ${e.message}`); }
}

function drawEditor() {
  const shape = document.createElementNS(SVG, "path");
  const path = editorContours.map((p) => {   // the same curve as the font, as SVG path text
    const n = p.length, mid = (a, b) => `${(a[0] + b[0]) / 2} ${(a[1] + b[1]) / 2}`;
    let d = `M${mid(p[n - 1], p[0])}`;
    for (let i = 0; i < n; i++) d += ` Q${p[i][0]} ${p[i][1]} ${mid(p[i], p[(i + 1) % n])}`;
    return `${d}Z`;
  }).join(" ");
  shape.setAttribute("d", path);
  shape.setAttribute("class", "shape");
  const items = [shape];
  editorContours.forEach((contour, ci) => contour.forEach(([x, y], pi) => {
    const dot = document.createElementNS(SVG, "circle");
    dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", 14);
    dot.setAttribute("class", "pt");
    dot.addEventListener("pointerdown", (e) => { e.preventDefault(); dragging = [ci, pi]; $("editor-svg").setPointerCapture(e.pointerId); });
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
    edited = new Set((await api(`/api/session/${session}/edit`, { char: editorChar, contours: editorContours })).edited);
    delete flagged[editorChar];
    $("editor").close(); scheduleRebuild(0);
  } catch (e) { fail(`The letter could not be saved: ${e.message}`); }
};
$("editor-reset").onclick = async () => {
  edited = new Set((await api(`/api/session/${session}/edit`, { char: editorChar, contours: null })).edited);
  $("editor").close(); scheduleRebuild(0);
};
$("editor-cancel").onclick = () => $("editor").close();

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
    line.className = `waterfall-line${px > 30 ? " tall" : ""}`;   // big sizes take two ruled lines (descenders)
    line.innerHTML = `<small>${px}</small><span class="in-font" style="font-size:${px}px">The quick brown fox jumps over the lazy dog</span>`;
    return line;
  }));
}

$("save-specimen").onclick = () => {   // the specimen drawn on a ruled page, with the real font file
  const family = getComputedStyle(document.documentElement).getPropertyValue("--user-font").trim();
  const W = 1600, gap = 84, left = 150, canvas = document.createElement("canvas");
  const lines = [[$("family").value, 110], ["ABCDEFGHIJKLMNOPQRSTUVWXYZ", 60], ["abcdefghijklmnopqrstuvwxyz", 60],
    ["0123456789 .,:;-'", 60], ["Sphinx of black quartz, judge my vow.", 52], ["Halo semuanya, ini tulisanku.", 52]];
  canvas.width = W; canvas.height = gap * (lines.length + 2);
  const g = canvas.getContext("2d");
  g.fillStyle = "#FBFCFE"; g.fillRect(0, 0, W, canvas.height);
  g.fillStyle = "#A9C7E8";
  for (let y = gap; y < canvas.height; y += gap) g.fillRect(0, y, W, 2);
  g.fillStyle = "#E0525A"; g.fillRect(110, 0, 3, canvas.height);
  g.fillStyle = "#1D3C8F";
  lines.forEach(([text, px], i) => { g.font = `${px}px ${family}`; g.fillText(text, left, gap * (i + 1) - 8); });
  g.font = "24px 'Atkinson Hyperlegible', sans-serif"; g.fillStyle = "#5B636E";
  g.fillText($("spec-meta").textContent, left, gap * (lines.length + 1) - 12);
  canvas.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${($("family").value || "My Handwriting").replace(/ /g, "_")}_specimen.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
};
