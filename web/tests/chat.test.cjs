const fs = require("node:fs");
const assert = require("node:assert/strict");

const chat = fs.readFileSync("web/chat.html", "utf8");
const home = fs.readFileSync("web/index.html", "utf8");

assert.match(chat, /\/v1\/model\/generate/);\nassert.match(chat, /\/v1\/gpu\/jobs/);\nassert.match(chat, /\/v1\/gpu\/status/);\nassert.match(chat, /Kaggle GPU/);
assert.match(chat, /Authorization.*Bearer/);
assert.match(chat, /sessionStorage\.setItem\("arul-runtime-token"/);
assert.doesNotMatch(chat, /localStorage\.setItem\(["']arul-runtime-token/);
assert.match(chat, /SpeechRecognition\|\|window\.webkitSpeechRecognition/);
assert.match(chat, /SpeechSynthesisUtterance/);
assert.match(chat, /மாடல் பதில் என்று கற்பனை செய்து காட்டவில்லை/);
assert.match(chat, /ARUL Runtime/);
assert.match(home, /href="\.\/chat\.html"/);
console.log("ARUL Chat UI safety and integration checks passed.");
