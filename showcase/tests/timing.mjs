// node tests/timing.mjs  -- wall-clock time per poster, browser engine, one thread
import fs from "node:fs";
import vm from "node:vm";
const root = new URL("..", import.meta.url), read = f => fs.readFileSync(new URL(f, root), "utf8");
vm.runInThisContext(read("demo/engine.js") + "\n;globalThis.E={Net,move,clone,isClean,Anneal,rng,randomBrief,HORIZON};");
const P = JSON.parse(read("demo/weights.json")), b = Buffer.from(P.b64, "base64");
const net = new E.Net(P.meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), r = E.rng(99), N = 60;
const briefs = Array.from({ length: N + 10 }, () => E.randomBrief(r, 3, 6));
function run(name, solve) {
  for (const s of briefs.slice(0, 10)) solve(E.clone(s));            // warm up
  const t = performance.now();
  let clean = 0;
  for (const s of briefs.slice(10)) clean += E.isClean(solve(E.clone(s)));
  console.log(name.padEnd(18), ((performance.now() - t) / N).toFixed(0).padStart(5), "ms per poster, clean", (clean / N).toFixed(2));
}
run("policy", s => { for (let t = 0; t < E.HORIZON; t++) E.move(s, net.act(s, t).a); return s; });
for (const q of [1000, 3000, 10000]) run("annealing " + q, s => { const a = new E.Anneal(s, q, r, 0.5, 0.02); a.run(q); return a.best; });
