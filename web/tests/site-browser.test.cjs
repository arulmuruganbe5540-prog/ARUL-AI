const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const root = path.resolve("web");
const mime = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8" };

const server = http.createServer((req, res) => {
  const pathname = decodeURIComponent(new URL(req.url, "http://127.0.0.1").pathname);
  const relative = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  const file = path.resolve(root, relative);
  if (!file.startsWith(root + path.sep) && file !== path.join(root, "index.html")) return res.writeHead(403).end("Forbidden");
  fs.readFile(file, (error, data) => {
    if (error) return res.writeHead(404).end("Not found");
    res.writeHead(200, { "Content-Type": mime[path.extname(file)] || "application/octet-stream" });
    res.end(data);
  });
});

(async () => {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = "http://127.0.0.1:" + server.address().port;
  let browser;
  try {
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({ acceptDownloads: true });
    const pageErrors = [];
    page.on("pageerror", (error) => pageErrors.push(error.message));
    await page.addInitScript(() => {
      window.__openedUrls = [];
      window.open = (url) => { window.__openedUrls.push(String(url)); return null; };
    });

    // Homepage: all tabs activate the intended section and all internal links resolve.
    await page.goto(base + "/index.html");
    const tabs = page.locator("button.tab");
    assert.equal(await tabs.count(), 7, "Homepage should expose all seven navigation tabs");
    for (let i = 0; i < await tabs.count(); i++) {
      const tab = tabs.nth(i);
      const target = await tab.getAttribute("data-tab");
      await tab.click();
      assert.equal(await tab.getAttribute("aria-selected"), "true");
      assert.equal(await page.locator("#" + target + ".section.active").count(), 1, "Tab should activate its matching section");
    }
    for (const href of await page.locator('a[href^="./"]').evaluateAll((links) => links.map((a) => a.getAttribute("href")))) {
      const response = await page.request.get(new URL(href, base + "/index.html").toString());
      assert.equal(response.status(), 200, "Internal page link should resolve: " + href);
    }

    await page.locator('a[href="./chat.html"]').click();
    assert.match(page.url(), /\/chat\.html$/, "Chat link should navigate without triggering homepage tab logic");
    await page.goBack();

    // ARUL Chat: page loads, example prompts work, and sending without a token requires setup (no fake response).
    await page.goto(base + "/chat.html");
    await page.locator(".example").first().click();
    assert.match(await page.locator("#prompt").inputValue(), /கதையை/);
    await page.locator("#prompt").fill("சோதனை செய்தி");
    await page.locator("#sendBtn").click();
    assert.equal(await page.locator("#settings").evaluate((dialog) => dialog.open), true, "Chat must request Runtime setup before sending");
    assert.equal(await page.evaluate(() => sessionStorage.getItem("arul-runtime-token")), null, "No Runtime token should be stored before user entry");
    await page.locator("#cancelSettings").click();
    await page.locator("#newChat").click();
    assert.equal(await page.locator("#welcome").count(), 1, "New chat should reset the in-memory conversation");

    // Training Lab: provider options, persistence, notebook actions, and export.
    await page.goto(base + "/training-lab.html");
    const provider = page.locator("#provider");
    await provider.selectOption("cpu");
    assert.equal(await page.locator("#openProvider").isDisabled(), true, "CPU option must not open a fake cloud service");
    await provider.selectOption("kaggle");
    assert.equal(await page.locator("#openProvider").isDisabled(), false);
    await page.locator("#openProvider").click();
    assert.ok((await page.evaluate(() => window.__openedUrls)).some((url) => url.includes("kaggle.com")));
    await provider.selectOption("colab");
    await page.locator("#saveChoice").click();
    assert.equal(await page.evaluate(() => localStorage.getItem("arul-gpu-choice")), "colab");
    await page.locator("#addCell").click();
    assert.equal(await page.locator("#cells .cell").count(), 2);
    const trainingDownload = page.waitForEvent("download");
    await page.locator("#export").click();
    assert.match((await trainingDownload).suggestedFilename(), /\.ipynb$/);
    await page.locator("#clear").click();
    assert.equal(await page.locator("#cells .cell").count(), 0);

    // Cloud Lab: local notebook operations and explicit disconnected-runtime errors.
    await page.goto(base + "/cloud-lab.html");
    await page.locator("#add").click();
    assert.equal(await page.locator("#cells .cell").count(), 2);
    await page.locator("#save").click();
    assert.match(await page.locator("#message").innerText(), /சேமிக்கப்பட்டது/);
    await page.reload();
    assert.equal(await page.locator("#cells .cell").count(), 2, "Saved notebook draft should restore after reload");
    const cloudDownload = page.waitForEvent("download");
    await page.locator("#export").click();
    assert.match((await cloudDownload).suggestedFilename(), /\.ipynb$/);

    // Keep this browser test deterministic: exercise the missing-URL validation instead of making a live cross-origin Render request.
    await page.locator("#apiUrl").fill("");
    await page.locator("#connectRuntime").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime URL"));
    assert.equal(await page.locator("#apiState").innerText(), "பிழை");
    await page.locator("#refreshRuntime").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime Token"));
    await page.locator("#startTraining").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime Token"));
    await page.locator("#stopTraining").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime Token"));
    await page.locator("#loadVersions").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime Token"));
    await page.locator("#scanDataQuality").click();
    await page.waitForFunction(() => document.querySelector("#dataQualityOutput").textContent.includes("Runtime Token"));
    await page.locator("#runEval").click();
    await page.waitForFunction(() => document.querySelector("#evalOutput").textContent.includes("Runtime Token"));
    await page.locator("#refreshMetrics").click();
    await page.waitForFunction(() => document.querySelector("#runtimeOutput").textContent.includes("Runtime Token"));
    await page.locator("#runQAEvaluation").click();
    await page.waitForFunction(() => document.querySelector("#qaRuntimeOutput").textContent.includes("JSONL"));

    // Report upload controls reject malformed local files instead of crashing the page.
    await page.locator("#qaReportFile").setInputFiles({ name: "bad.json", mimeType: "application/json", buffer: Buffer.from("{bad json") });
    await page.waitForFunction(() => document.querySelector("#qaReportState").textContent.includes("பிழை"));
    await page.locator("#kaggleReportFile").setInputFiles({ name: "bad.json", mimeType: "application/json", buffer: Buffer.from("{bad json") });
    await page.waitForFunction(() => document.querySelector("#kaggleReportState").textContent.includes("பிழை"));

    assert.deepEqual(pageErrors, [], "Pages should not produce uncaught JavaScript errors");
    process.stdout.write("Browser tests passed: 7 homepage tabs, internal links, Training Lab provider/save/export/clear, Cloud Lab persistence/export, disconnected runtime error handling, malformed report uploads, and zero uncaught page errors.\n");
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
})().catch((error) => {
  process.stderr.write((error && error.stack) || String(error));
  process.exitCode = 1;
});
