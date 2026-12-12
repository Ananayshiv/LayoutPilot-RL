// node demo/build.mjs  ->  LayoutPilot-Live.html, one self-contained file (works offline)
import fs from "node:fs";
const root = new URL("..", import.meta.url), read = f => fs.readFileSync(new URL(f, root), "utf8");
const results = fs.existsSync(new URL("results.json", root)) ? read("results.json") : "null";
const html = read("demo/page.html")
  .replace("__ENGINE__", () => read("demo/engine.js"))
  .replace("__WEIGHTS__", () => read("demo/weights.json"))
  .replace("__RESULTS__", () => results);
fs.writeFileSync(new URL("LayoutPilot-Live.html", root), html);
console.log("LayoutPilot-Live.html", (html.length / 1e6).toFixed(2), "MB", results === "null" ? "(no results yet)" : "");
