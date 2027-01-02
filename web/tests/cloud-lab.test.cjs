const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const html = fs.readFileSync("web/cloud-lab.html", "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/gi)].map((m) => m[1]);
assert.equal(scripts.length, 1, "Cloud Lab should have one inline application script");
assert.ok(html.includes('id="kaggleAction"'), "Cloud Lab must expose the secure Kaggle Actions bridge");
assert.ok(html.includes("actions/workflows/kaggle-training.yml"), "Kaggle Actions bridge must target the dedicated training workflow");
new vm.Script(scripts[0], { filename: "web/cloud-lab.html:inline-script" });

const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
for (const match of scripts[0].matchAll(/document\.getElementById\(["']([^"']+)["']\)/g)) {
  assert.ok(ids.has(match[1]), "Missing HTML element id: " + match[1]);
}
for (const route of [
  "/health",
  "/v1/training/status",
  "/v1/data/quality",
  "/v1/training/start",
  "/v1/training/v17/upload",
  "/v1/training/v17/start",
  "/v1/training/stop",
  "/v1/training/versions",
  "/v1/model/generate",
  "/v1/model/evaluate",
  "/v1/model/evaluate/capabilities",
  "/v1/media/image/upload",
  "/v1/media/image/generate",
  "/v1/media/still_video/upload",
  "/v1/media/still_video/generate",
]) {
  assert.ok(scripts[0].includes(route), "Cloud Lab missing runtime route: " + route);
}

for (const id of ["v17-finetune", "v17Zip", "v17Corpus", "uploadV17", "startV17", "v17State", "kaggle-report", "kaggleReportFile", "kaggleReportState", "kaggleReportSummary", "kaggleReportOutput", "qa-evaluation-report", "qaReportFile", "qaReportState", "qaReportSummary", "qaCaseList", "qaReportOutput", "qa-runtime-evaluation", "qaRuntimeFile", "qaRuntimeState", "runQAEvaluation", "qaRuntimeSummary", "qaRuntimeCases", "qaRuntimeOutput", "capability-runtime-evaluation", "capabilityRuntimeFile", "capabilityRuntimeState", "runCapabilityEvaluation", "capabilityRuntimeSummary", "capabilityRuntimeCases", "capabilityRuntimeOutput", "media-generation", "mediaTask", "mediaModelZip", "uploadMediaModel", "mediaSourceImage", "mediaFrameCount", "generateMediaImage", "generateMediaVideo", "mediaPreview", "mediaPreviewImage", "mediaDownload", "mediaState", "mediaOutput"]) {
  assert.ok(ids.has(id), "Missing Kaggle report viewer element: " + id);
}
assert.ok(scripts[0].includes('await file.text()'), "Kaggle report must be read locally in the browser");
assert.ok(scripts[0].includes('report.project!=="ARUL AI"'), "Kaggle report must validate its project marker");

assert.ok(scripts[0].includes('report.decoding!=="greedy deterministic"'), "Q&A report viewer must validate evaluation type");
assert.ok(scripts[0].includes("report.results.length"), "Q&A report viewer must validate result count");
assert.ok(scripts[0].includes('api("/v1/training/v17/upload"'), "Cloud Lab must upload v17 inputs to the runtime");
assert.ok(scripts[0].includes('api("/v1/training/v17/start"'), "Cloud Lab must start v17 fine-tuning from the website");
assert.ok(scripts[0].includes('api("/v1/model/evaluate"'), "Cloud Lab must call the Q&A evaluation runtime endpoint");
assert.ok(scripts[0].includes('api("/v1/model/evaluate/capabilities"'), "Cloud Lab must call the capability evaluation runtime endpoint");
assert.ok(scripts[0].includes("split(/\\r?\\n/)"), "JSONL upload handlers must split CRLF and LF lines");
assert.ok(scripts[0].includes("record.language=item.language"), "Cloud Lab must preserve Tamil/English benchmark labels");
assert.ok(scripts[0].includes("/v1/media/"), "Cloud Lab must call the authenticated ARUL media endpoints");
assert.ok(scripts[0].includes("URL.createObjectURL(blob)"), "Cloud Lab must preview generated media locally");
console.log("Cloud Lab inline JavaScript syntax, DOM IDs, runtime routes, and report viewers: OK");
