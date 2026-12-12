// The environment, the score and the policy network, ported from studio/*.py.
// tests/parity.mjs checks this file against PyTorch.
const G = 0.025, MARGIN = 0.05, MAX_E = 8, HORIZON = 40, NM = 8, STAY = 64;
const MOVES = [1, 5].flatMap(s => [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([x, y]) => [x * s, y * s]));
const SIZES = [[18, 28, 4, 6], [14, 22, 2, 4], [12, 20, 4, 8], [8, 14, 2, 4], [4, 8, 2, 4], [4, 8, 4, 6]];
const W = { overlap: 1.5, subject: 1.5, order: 1, align: 0.35, gap: 0.35, broken: 0.5 };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// state = { els: [{x,y,w,h,role}], subj: [{x,y,w,h}] }, elements sorted in reading order
const clone = s => ({ els: s.els.map(e => ({ ...e })), subj: s.subj });
const inter = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
  Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));

function penalties(s) {
  const E = s.els, n = E.length, p = { overlap: 0, subject: 0, order: 0, align: 0, gap: 0, broken: 0 }, bad = new Set();
  let links = 0;
  for (let i = 0; i < n; i++) {
    const a = E[i], aa = a.w * a.h;
    let near = 1;
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const b = E[j];
      const o = inter(a, b);
      if (o > 1e-6) bad.add(i);
      if (j > i) p.overlap += o / Math.min(aa, b.w * b.h);
      near = Math.min(near, Math.abs(a.x - b.x), Math.abs(a.x + a.w / 2 - b.x - b.w / 2), Math.abs(a.x + a.w - b.x - b.w));
    }
    p.align += Math.min(near, 0.1) / 0.1;
    for (const b of s.subj) { const o = inter(a, b); p.subject += o / aa; if (o > 1e-6) bad.add(i); }
    if (i + 1 < n && E[i + 1].role < 4) {
      const gap = E[i + 1].y - a.y - a.h;
      links++;
      if (gap < -1e-4) bad.add(i).add(i + 1);
      p.order += clamp(-gap, 0, 0.3) / 0.3;
      p.gap += clamp(gap - 0.1, 0, 0.3) / 0.3;
    }
  }
  p.overlap /= n; p.subject /= n; p.align /= n; p.broken = bad.size / n;
  p.order /= Math.max(links, 1); p.gap /= Math.max(links, 1);
  return p;
}
const score = s => { const p = penalties(s); return 1 - Object.keys(W).reduce((t, k) => t + W[k] * p[k], 0); };
const isClean = s => penalties(s).broken === 0;

const snap = v => Math.round(v / G) * G;
function place(e, x, y) { e.x = snap(clamp(x, MARGIN, 1 - MARGIN - e.w)); e.y = snap(clamp(y, MARGIN, 1 - MARGIN - e.h)); }
function move(s, a) {
  if (a === STAY) return;
  const e = s.els[a >> 3], m = MOVES[a % NM];
  place(e, e.x + m[0] * G, e.y + m[1] * G);
}

function randomBrief(rnd, nMin = 4, nMax = 6) {
  const ri = (a, b) => a + Math.floor(rnd() * (b - a + 1));
  const n = ri(nMin, nMax), roles = [0, 3];
  while (roles.length < n) roles.push([1, 2, 2, 4, 5][ri(0, 4)]);
  roles.sort((a, b) => a - b);
  const els = roles.map(role => {
    const z = SIZES[role], w = ri(z[0] / 2, z[1] / 2) * 2, h = ri(z[2], z[3]);
    return { role, w: w * G, h: h * G, x: ri(2, 38 - w) * G, y: ri(2, 38 - h) * G };
  });
  const subj = Array.from({ length: ri(1, 2) }, () => {
    const w = ri(8, 14), h = ri(8, 16);
    return { x: ri(0, 40 - w) * G, y: ri(0, 40 - h) * G, w: w * G, h: h * G };
  });
  return { els, subj };
}

// ---- policy network ----
class Net {
  constructor(meta, buffer) {
    this.cfg = meta.cfg; this.p = {};
    const all = new Float32Array(buffer);
    for (const [name, off, shape] of meta.tensors) this.p[name] = { d: all.subarray(off, off + shape.reduce((a, b) => a * b, 1)), s: shape };
  }
  lin(name, x, n) {                       // x: n rows -> n rows
    const W = this.p[name + ".weight"], w = W.d, b = this.p[name + ".bias"].d, o = W.s[0], i = W.s[1], y = new Float32Array(n * o), i4 = i & ~3;
    for (let r = 0; r < n; r++) {
      const xi = r * i, yi = r * o;
      for (let k = 0; k < o; k++) {
        const wi = k * i;
        let t0 = b[k], t1 = 0, t2 = 0, t3 = 0, j = 0;
        for (; j < i4; j += 4) { t0 += w[wi + j] * x[xi + j]; t1 += w[wi + j + 1] * x[xi + j + 1]; t2 += w[wi + j + 2] * x[xi + j + 2]; t3 += w[wi + j + 3] * x[xi + j + 3]; }
        for (; j < i; j++) t0 += w[wi + j] * x[xi + j];
        y[yi + k] = t0 + t1 + t2 + t3;
      }
    }
    return y;
  }
  ln(name, x, n) {
    const g = this.p[name + ".weight"].d, b = this.p[name + ".bias"].d, d = g.length, y = new Float32Array(n * d);
    for (let r = 0; r < n; r++) {
      let m = 0, v = 0;
      for (let j = 0; j < d; j++) m += x[r * d + j];
      m /= d;
      for (let j = 0; j < d; j++) v += (x[r * d + j] - m) ** 2;
      const s = 1 / Math.sqrt(v / d + 1e-5);
      for (let j = 0; j < d; j++) y[r * d + j] = (x[r * d + j] - m) * s * g[j] + b[j];
    }
    return y;
  }
  forward(s, t) {                         // -> Float32Array(65) of logits, -1e9 where illegal
    const { d: D, layers: L, heads: H } = this.cfg, n = s.els.length, R = [...s.els, ...s.subj], T = R.length;
    const tok = new Float32Array(T * 18), pair = new Float32Array(T * T * 9), pos = R.map((_, i) => i < n ? i / MAX_E : 0);
    const edges = R.map(r => [r.x, r.x + r.w / 2, r.x + r.w, r.y, r.y + r.h / 2, r.y + r.h]);
    R.forEach((r, i) => {
      const o = i * 18;
      [r.x, r.y, r.w, r.h, r.x + r.w, r.y + r.h, r.x + r.w / 2, r.y + r.h / 2].forEach((v, k) => { tok[o + k] = v * 2 - 1; });
      tok[o + 8 + (i < n ? r.role : 6)] = 1;
      tok[o + 15] = pos[i]; tok[o + 16] = 1 - t / HORIZON; tok[o + 17] = n / MAX_E;
      for (let j = 0; j < T; j++) {
        const q = (i * T + j) * 9, a = edges[i], b = edges[j];
        for (let k = 0; k < 6; k++) pair[q + k] = (b[k] - a[k]) * 4;
        pair[q + 6] = (b[0] - a[2]) * 4; pair[q + 7] = (b[3] - a[5]) * 4; pair[q + 8] = (pos[j] - pos[i]) * 4;
      }
    });
    const relu = v => { for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0; return v; };
    const bias = this.lin("pair.2", relu(this.lin("pair.0", pair, T * T)), T * T), hd = D / H;
    const seen = new Float32Array(T * T);
    let x = this.lin("embed", tok, T);
    for (let l = 0; l < L; l++) {
      const B = `blocks.${l}.`, qkv = this.lin(B + "qkv", this.ln(B + "n1", x, T), T), mix = new Float32Array(T * D);
      for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
        const att = new Float64Array(T);
        let mx = -Infinity, z = 0;
        for (let j = 0; j < T; j++) {
          let a = 0;
          for (let k = 0; k < hd; k++) a += qkv[i * 3 * D + h * hd + k] * qkv[j * 3 * D + D + h * hd + k];
          att[j] = a / Math.sqrt(hd) + bias[(i * T + j) * H * L + l * H + h];
          mx = Math.max(mx, att[j]);
        }
        for (let j = 0; j < T; j++) z += (att[j] = Math.exp(att[j] - mx));
        if (l === L - 1) for (let j = 0; j < T; j++) seen[i * T + j] += att[j] / z / H;
        for (let j = 0; j < T; j++) for (let k = 0; k < hd; k++) mix[i * D + h * hd + k] += att[j] / z * qkv[j * 3 * D + 2 * D + h * hd + k];
      }
      const o = this.lin(B + "out", mix, T);
      for (let i = 0; i < x.length; i++) x[i] += o[i];
      const f = this.lin(B + "ff.2", relu(this.lin(B + "ff.0", this.ln(B + "n2", x, T), T)), T);
      for (let i = 0; i < x.length; i++) x[i] += f[i];
    }
    x = this.ln("norm", x, T);
    const pooled = new Float32Array(D);
    for (let i = 0; i < T; i++) for (let k = 0; k < D; k++) pooled[k] += x[i * D + k] / T;
    const out = new Float32Array(65).fill(-1e9);
    out.set(this.lin("move", x, n), 0);
    out[STAY] = this.lin("stay", pooled, 1)[0];
    this.att = seen;                        // last layer, averaged over heads: row = reader, column = what it reads
    if (this.p["value.0.weight"]) this.value = this.lin("value.2", relu(this.lin("value.0", pooled, 1)), 1)[0];
    return out;
  }
  act(s, t) { const l = this.forward(s, t); let b = 0; for (let i = 1; i < 65; i++) if (l[i] > l[b]) b = i; return { a: b, logits: l }; }
}

// ---- search baselines; every call to score() is counted ----
function greedyMove(s) {
  let best = score(s), a = STAY, q = 0;
  const base = best;
  for (let i = 0; i < s.els.length * NM; i++) {
    const c = clone(s); move(c, i); q++;
    const v = score(c);
    if (v > best + 1e-6) { best = v; a = i; }
  }
  return { a, q, gain: best - base };
}
class Anneal {                            // same moves, same schedule family as studio/search.py
  constructor(s, total, rnd, t0 = 0.15, t1 = 0.02) {
    Object.assign(this, { s: clone(s), total, rnd, t0, t1, i: 0, cur: score(s), best: clone(s) });
    this.bestScore = this.cur;
  }
  run(k) {
    for (; k-- > 0 && this.i < this.total; this.i++) {
      const T = this.t0 * (this.t1 / this.t0) ** (this.i / Math.max(this.total - 1, 1)), c = clone(this.s);
      move(c, Math.floor(this.rnd() * c.els.length) * NM + Math.floor(this.rnd() * NM));
      const v = score(c);
      if (v >= this.cur || this.rnd() < Math.exp((v - this.cur) / T)) { this.s = c; this.cur = v; }
      if (this.cur > this.bestScore) { this.bestScore = this.cur; this.best = clone(this.s); }
    }
    return this.i >= this.total;
  }
}
const rng = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
