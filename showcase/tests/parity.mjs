// node tests/parity.mjs  -- the browser engine must match PyTorch
import fs from "node:fs";
import vm from "node:vm";
const root = new URL("..", import.meta.url);
const read = f => fs.readFileSync(new URL(f, root), "utf8");
vm.runInThisContext(read("demo/engine.js") + "\n;globalThis.E={Net,score,move,clone,isClean,greedyMove,Anneal,rng,randomBrief,HORIZON};");
const { meta, b64 } = JSON.parse(read("demo/weights.json"));
const buf = Buffer.from(b64, "base64"), net = new E.Net(meta, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const cases = JSON.parse(read("tests/parity.json"));
let dScore = 0, dLogit = 0, dValue = 0, same = 0;
for (const c of cases) {
  dScore = Math.max(dScore, Math.abs(E.score(c.state) - c.score));
  net.forward(c.state, 0).forEach((v, i) => { if (c.logits[i] > -1e8) dLogit = Math.max(dLogit, Math.abs(v - c.logits[i])); });
  dValue = Math.max(dValue, Math.abs(net.value - c.value));
  const s = E.clone(c.state);
  for (let t = 0; t < E.HORIZON; t++) E.move(s, net.act(s, t).a);
  same += Math.abs(E.score(s) - c.final) < 1e-3;
}
console.log({ cases: cases.length, maxScoreDiff: dScore, maxLogitDiff: dLogit, maxValueDiff: dValue, sameFinalScore: same });
const t0 = performance.now(), r = E.rng(1);
let clean = 0, N = 50;
for (let i = 0; i < N; i++) { const s = E.randomBrief(r); for (let t = 0; t < E.HORIZON; t++) E.move(s, net.act(s, t).a); clean += E.isClean(s); }
console.log("JS random briefs: clean", clean / N, "| ms per layout", ((performance.now() - t0) / N).toFixed(1));
if (dScore > 1e-4 || dLogit > 1e-2 || dValue > 1e-2 || same < cases.length * 0.98) { console.error("PARITY FAILED"); process.exit(1); }
console.log("parity ok");
