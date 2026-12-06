// TULISANKU: a photo of a rough sketch -> check the letters the AI found -> your font, in the studio.
import { $, api, fail, getJSON, show } from "./api.js";
import { openStudio, setupStudio } from "./studio.js";

let config = null, photo = null, scanned = [];

// ---------- 1. the photo ----------

async function shrink(file) {          // at most 2000 px: plenty to read letters, and a small upload
  const bitmap = await createImageBitmap(file);   // also turns the photo the right way up
  const s = Math.min(1, 2000 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * s); canvas.height = Math.round(bitmap.height * s);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function usePhoto(file) {
  if (!file) return;
  try {
    photo = await shrink(file);
  } catch {
    fail("This photo could not be opened. Use a JPEG or PNG photo.");
    return;
  }
  $("typed").value = "";
  await read();
}

function resetReview() {               // a new sketch starts from a clean page
  scanned = [];
  $("letters").replaceChildren();
  $("boxes").replaceChildren();
  $("review-summary").textContent = "";
  $("review-hint").textContent = "";
  for (const id of ["camera", "gallery"]) $(id).value = "";   // choosing the same photo again still works
}

for (const id of ["camera", "gallery"]) $(id).addEventListener("change", (e) => usePhoto(e.target.files[0]));
const drop = $("drop");
for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); usePhoto(e.dataTransfer.files[0]); });

// ---------- 2. reading it, and checking the letters ----------

async function read() {
  show("review");
  $("overview").src = photo;
  $("boxes").replaceChildren();
  $("letters").replaceChildren();
  $("review-summary").textContent = "Reading your sketch…";
  $("scanning").hidden = false;
  $("make").disabled = true;
  try {
    const data = await api("/api/scan", { image: photo, text: $("typed").value });
    scanned = data.letters;
    $("overview").src = data.overview;
    $("review-summary").textContent = data.summary;
    renderLetters(true);
  } catch (e) {
    show("home");
    fail(e.message);
  } finally {
    $("scanning").hidden = true;
  }
}

$("overview").addEventListener("load", () => {   // a single long line of letters becomes a scrollable strip
  const img = $("overview");
  $("photo").classList.toggle("strip", img.naturalWidth / img.naturalHeight > 5);
});
$("reread").onclick = () => read();
$("review-back").onclick = () => { resetReview(); show("home"); };

function useLetter(item, on) {       // one letter per character: using this one drops the others
  item.use = on;
  if (on) for (const other of scanned) if (other !== item && other.char === item.char) other.use = false;
}

const isLetter = (c) => c.length === 1 && config.chars.includes(c);
const isMark = (c) => c.length === 1 && config.punctuation.includes(c);   // punctuation: used as you wrote it

function renderLetters(arriving = false) {
  const valid = (c) => isLetter(c) || isMark(c);
  $("letters").replaceChildren(...scanned.map((item) => {
    const card = document.createElement("div");
    card.className = `letter${item.confidence < 0.6 ? " unsure" : ""}${item.use ? "" : " off"}${valid(item.char) ? "" : " invalid"}`;
    const img = Object.assign(document.createElement("img"), { src: item.png, alt: `letter ${item.id + 1}` });
    const input = Object.assign(document.createElement("input"), { className: "label", maxLength: 1, value: item.char });
    input.setAttribute("aria-label", `Which character is mark ${item.id + 1}?`);
    input.oninput = () => { item.char = input.value; if (valid(item.char)) useLetter(item, true); renderLetters(); };
    const guesses = document.createElement("div");
    guesses.className = "guesses";
    for (const [c, p] of item.top3.length > 1 ? item.top3 : []) {
      const b = Object.assign(document.createElement("button"), { textContent: c, title: `${Math.round(p * 100)}% sure` });
      b.className = c === item.char ? "on" : "";
      b.onclick = () => { item.char = c; useLetter(item, true); renderLetters(); };
      guesses.append(b);
    }
    const use = document.createElement("label");
    use.className = "use";
    const box = Object.assign(document.createElement("input"), { type: "checkbox", checked: item.use });
    box.onchange = () => { useLetter(item, box.checked); renderLetters(); };
    use.append(box, "use");
    card.append(img, input, guesses, use);
    return card;
  }));
  $("boxes").replaceChildren(...scanned.map((item, i) => {
    const b = document.createElement("div");
    b.className = `box${item.use ? "" : " off"}${item.confidence < 0.6 ? " unsure" : ""}`;
    const [x, y, w, h] = item.box;
    Object.assign(b.style, { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%`,
      animationDelay: arriving ? `${Math.min(i * 40, 1200)}ms` : "0ms", animationDuration: arriving ? "" : "0s" });
    b.dataset.label = item.char;
    return b;
  }));
  const used = scanned.filter((s) => s.use && isLetter(s.char));
  const marks = scanned.filter((s) => s.use && isMark(s.char) && s.placed);
  const capital = used.some((s) => /[A-Z]/.test(s.char));
  $("make").disabled = used.length < config.min_letters;
  // say which letters the AI has to write without having seen them: the lowercase matter most
  const have = new Set(used.map((s) => s.char));
  const unseen = [..."abcdefghijklmnopqrstuvwxyz"].filter((c) => !have.has(c));
  const others = [...config.chars].filter((c) => !have.has(c)).length;
  $("review-hint").textContent = !used.length ? "Tick at least one letter to make your font."
    : `${used.length} letter${used.length === 1 ? "" : "s"} will be used; the AI writes the other ${others} in your style.`
      + (unseen.length >= 6
        ? ` It has not seen how you write ${unseen.join(" ")}. For more of the font to be really yours, write a`
          + " sentence with every letter, such as “Sphinx of black quartz, judge my vow”."
        : used.length < config.good_letters ? " More letters make the font closer to your handwriting." : "")
      + (marks.length ? ` Your ${marks.map((s) => s.char).join(" ")} ${marks.length === 1 ? "is" : "are"} used as you wrote ${marks.length === 1 ? "it" : "them"}.` : "")
      + (capital ? "" : " Without a capital letter, the size of the letters is estimated.");
}

// ---------- 3. making the font ----------

$("make").onclick = async () => {
  const letters = {}, marks = {};
  for (const s of scanned) {
    if (s.use && isLetter(s.char)) letters[s.char] = s.png;
    else if (s.use && isMark(s.char) && s.placed) marks[s.char] = s.placed;   // placed on the line by the reader
  }
  $("make").disabled = true;
  $("review-summary").textContent = "Writing your other letters…";
  try {
    const data = await api("/api/generate", { name: $("name").value, glyphs: letters, marks });
    await openStudio(data, data.font.family);
  } catch (e) {
    fail(`Your font could not be made: ${e.message}`);
  } finally {
    $("make").disabled = false;
  }
};

(async () => {
  config = await getJSON("/api/config");
  setupStudio(config, () => { resetReview(); show("home"); });
})();
