// The live preview: your text written in your font on a ruled notebook page, drawn on a canvas
// from the font's own outlines (GET /api/font/<id>/outlines, tulisanku.font.outline_data).
// Slant, spacing and bounce are applied here with exactly the math the font file uses, so those
// sliders move the text instantly; weight is approximated while dragging (the outline is grown
// or thinned with a canvas stroke) until the rebuilt font arrives.
const PAPER = "#FBFCFE", RULE = "#A9C7E8", MARGIN = "#E0525A", INK = "#1D3C8F";

// TrueType "all off-curve" quadratic contour: the curve passes through the midpoints between points.
export function contourPath(points, path = new Path2D()) {
  const n = points.length;
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const start = mid(points[n - 1], points[0]);
  path.moveTo(start[0], start[1]);
  for (let i = 0; i < n; i++) {
    const m = mid(points[i], points[(i + 1) % n]);
    path.quadraticCurveTo(points[i][0], points[i][1], m[0], m[1]);
  }
  path.closePath();
  return path;
}

export class NotebookPreview {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.layer = document.createElement("canvas");  // the text, drawn apart so thinning cannot erase the rules
    this.data = null;
    this.state = { text: "", size: 34, slant: 0, spacing: 1, bounce: 0, weightDelta: 0 };
    this.frame = 0;
    new ResizeObserver(() => this.request()).observe(canvas);
  }

  setOutlines(data) { this.data = data; this.request(); }

  set(changes) { Object.assign(this.state, changes); this.request(); }

  request() {
    if (!this.frame) this.frame = requestAnimationFrame(() => { this.frame = 0; this.draw(); });
  }

  // One character's outline with bounce and slant applied (font units, y up) and its ink extent.
  glyph(ch, cache) {
    if (cache.has(ch)) return cache.get(ch);
    const d = this.data, g = d.glyphs[ch];
    let result = null;
    if (g && g.contours.length) {
      const { slant, bounce } = this.state;
      let polys = g.contours;
      if (bounce) {  // tulisanku.font._bounce: shift and tilt around the middle of the ink on the baseline
        const xs = polys.flat().map((p) => p[0]);
        const x0 = (Math.min(...xs) + Math.max(...xs)) / 2;
        const dy = bounce * g.bounce[0] * d.bouncePx * d.unitsPerPx;
        const a = (bounce * g.bounce[1] * d.bounceDegrees * Math.PI) / 180;
        const c = Math.cos(a), s = Math.sin(a);
        polys = polys.map((p) => p.map(([x, y]) => [c * (x - x0) - s * y + x0, s * (x - x0) + c * y + dy]));
      }
      if (slant) {  // a shear: x += y * tan(slant)
        const t = Math.tan((slant * Math.PI) / 180);
        polys = polys.map((p) => p.map(([x, y]) => [x + t * y, y]));
      }
      // spacing: the ink, but a tail below the line reaches under the neighbours (font.spacing_extent)
      const pts = polys.flat(), xs = pts.map((p) => p[0]);
      const body = pts.filter((p) => p[1] >= -d.tailCut).map((p) => p[0]);
      let xmin = Math.min(...xs), xmax = Math.max(...xs);
      if (body.length) {
        xmin = Math.max(xmin, Math.min(...body) - d.tailReach);
        xmax = Math.min(xmax, Math.max(...body) + d.tailReach);
      }
      const path = new Path2D();
      for (const p of polys) contourPath(p, path);
      result = { path, xmin, xmax };
    }
    cache.set(ch, result);
    return result;
  }

  // Width of a character in font units, as the font's advance: its spacing width + 2 side bearings.
  advance(ch, cache) {
    const d = this.data, sp = this.state.spacing;
    const g = this.glyph(ch, cache);
    return g ? g.xmax - g.xmin + 2 * d.sideBearing * sp : d.spaceWidth * sp;
  }

  layout(cache, width, scale) {
    const lines = [];
    for (const paragraph of this.state.text.split("\n")) {
      let line = [], lineWidth = 0;
      for (const word of paragraph.split(" ")) {
        const w = [...word].reduce((sum, ch) => sum + this.advance(ch, cache), 0) * scale;
        const space = line.length ? this.advance(" ", cache) * scale : 0;
        if (line.length && lineWidth + space + w > width) { lines.push(line); line = []; lineWidth = 0; }
        if (line.length) { line.push(" "); lineWidth += this.advance(" ", cache) * scale; }
        line.push(...word);
        lineWidth += w;
      }
      lines.push(line);
    }
    return lines;
  }

  draw() {
    const { canvas, ctx, layer, data, state } = this;
    const cssWidth = canvas.clientWidth;
    if (!cssWidth) return;
    const dpr = window.devicePixelRatio || 1;
    const marginX = cssWidth < 480 ? 36 : 56, left = marginX + 16, right = cssWidth - 18;
    const gap = Math.max(26, Math.round(state.size * 1.75));       // distance between the ruled lines
    const scale = data ? state.size / data.capHeight : 1;           // font units -> CSS pixels
    const cache = new Map();
    const lines = data ? this.layout(cache, right - left, scale) : [];
    const rows = Math.max(lines.length, 5) + 1;          // always a few ruled lines: a page, not a strip
    const cssHeight = gap * (rows + 0.6);
    if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
      canvas.width = layer.width = Math.round(cssWidth * dpr);
      canvas.height = layer.height = Math.round(cssHeight * dpr);
      canvas.style.height = `${cssHeight}px`;
    }
    // the page
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, cssWidth, cssHeight);
    ctx.fillStyle = RULE;
    for (let k = 1; k <= rows; k++) ctx.fillRect(0, Math.round(k * gap + gap * 0.3), cssWidth, 1);
    ctx.fillStyle = MARGIN;
    ctx.fillRect(marginX, 0, 2, cssHeight);
    if (!data) return;

    // the text, on its own layer
    const lc = layer.getContext("2d");
    lc.setTransform(1, 0, 0, 1, 0, 0);
    lc.clearRect(0, 0, layer.width, layer.height);
    lc.fillStyle = lc.strokeStyle = INK;
    lc.lineJoin = "round";
    const sb = data.sideBearing * state.spacing;
    const grow = state.weightDelta * data.unitsPerPx * 2;           // stroke width in font units
    const placed = [];
    lines.forEach((line, k) => {
      const baseline = (k + 1) * gap + gap * 0.3 - 1;               // letters rest on the line
      let x = left;
      for (const ch of line) {
        const g = this.glyph(ch, cache);
        if (g) {
          const m = [dpr * scale, 0, 0, -dpr * scale, dpr * (x + (sb - g.xmin) * scale), dpr * baseline];
          lc.setTransform(...m);
          lc.fill(g.path);
          if (grow > 0) { lc.lineWidth = grow; lc.stroke(g.path); }
          placed.push([g, m]);
        }
        x += this.advance(ch, cache) * scale;
      }
    });
    if (grow < 0) {  // thinner: erase a band along every outline
      lc.globalCompositeOperation = "destination-out";
      lc.lineWidth = -grow;
      for (const [g, m] of placed) { lc.setTransform(...m); lc.stroke(g.path); }
      lc.globalCompositeOperation = "source-over";
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(layer, 0, 0);
  }
}
