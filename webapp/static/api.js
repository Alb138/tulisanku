// Small helpers shared by the page's modules.
export const $ = (id) => document.getElementById(id);

export async function api(url, body) {
  const res = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "The server could not do that. Try again.");
  return data;
}

export async function getJSON(url) {
  const res = await fetch(url);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "The server could not do that. Try again.");
  return data;
}

let errorTimer = 0;
export function fail(message) {
  const el = $("error");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(errorTimer);
  errorTimer = setTimeout(() => { el.hidden = true; }, 9000);
}

export function show(screen) {
  for (const id of ["home", "review", "studio"]) $(id).hidden = id !== screen;
  $("error").hidden = true;
  window.scrollTo(0, 0);
}
