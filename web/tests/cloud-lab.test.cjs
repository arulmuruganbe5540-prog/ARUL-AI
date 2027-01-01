const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const html = fs.readFileSync("web/cloud-lab.html", "utf8");
const scripts = [...html.matchAll(/<script>([\\s\\S]*?)<\\/script>/gi)].map((m) => m[1]);
assert.equal(scripts.length, 1, "Cloud Lab should have one inline application script");
new vm.Script(scripts[0], { filename: "web/cloud-lab.html:inline-script" });

const ids = new Set([...html.matchAll(/\\bid="([^"]+)"/g)].map((m) => m[1]));
for (const match of scripts[0].matchAll(/document\\.getElementById\\(["']([^"']+)["']\\)/g)) {
  assert.ok(ids.has(match[1]), "Missing HTML element id: " + match[1]);
}
for (const route of [
  "/health",
  "/v1/training/status",
  "/v1/data/quality",
  "/v1/training/start",
  "/v1/training/stop",
  "/v1/training/versions",
  "/v1/model/generate",
]) {
  assert.ok(scripts[0].includes(route), "Cloud Lab missing runtime route: " + route);
}
console.log("Cloud Lab inline JavaScript syntax, DOM IDs, and runtime routes: OK");
