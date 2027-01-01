const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const root = path.resolve("web");
const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

const server = http.createServer((req, res) => {
  const pathname = decodeURIComponent(new URL(req.url, "http://127.0.0.1").pathname);
  const relative = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  const file = path.resolve(root, relative);
  if (!file.startsWith(root + path.sep) && file !== path.join(root, "index.html")) {
    res.writeHead(403).end("Forbidden");
    return;
  }
  fs.readFile(file, (error, data) => {
    if (error) {
      res.writeHead(404).end("Not found");
      return;
    }
    res.writeHead(200, { "Content-Type": mime[path.extname(file)] || "application/octet-stream" });
    res.end(data);
  });
});

(async () => {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const base = "http://127.0.0.1:" + address.port;
  let browser;
  try {
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({ acceptDownloads: true });
    const pageErrors = [];
    const openedUrls = [];
    page.on("pageerror", (error) => pageErrors.push(error.message));
    await page.addInitScript(() => {
      window.__openedUrls = [];
      window.open = (url) => {
        window.__openedUrls.push(String(url));
        return null;
      };
    });

    // Homepage: every navigation tab must activate its matching section.
    await page.goto(base + "/index.html");
    const tabs = page.locator("button.tab");
    const tabCount = await tabs.count();
    assert.ok(tabCount > 0, "Homepage should expose navigation tabs");
    for (let i = 0; i < tabCount; i++) {
      const tab = tabs.nth(i);
      const target = await tab.getAttribute("data-tab");
      await tab.click();
      assert.equal(await tab.getAttribute("aria-selected"), "true", "Clicked homepage tab should become selected");
      assert.ok(await page.locator("#" + target + ".section.active").count(), "Tab target should become active: " + target);
    }

    // Training Lab: test every action without using a paid or external runtime.
    await page.goto(base + "/training-lab.html");
    await page.locator("#addCell").click();
    assert.equal(await page.locator("#cells .cell").count(), 2, "Add cell should create a notebook cell");
    await page.locator("#saveChoice").click();
    assert.match(await page.locator("#message").innerText(), /சேமிக்கப்பட்டது/, "Save choice should report success");
    const trainingDownload = page.waitForEvent("download");
    await page.locator("#export").click();
    assert.match((await trainingDownload).suggestedFilename(), /\.ipynb$/, "Training Lab export should download an ipynb");
    await page.locator("#clear").click();
    assert.equal(await page.locator("#cells .cell").count(), 0, "Clear should remove notebook cells");
    await page.locator("#openProvider").click();
    openedUrls.push(...await page.evaluate(() => window.__openedUrls));
    assert.ok(openedUrls.some((url) => url.includes("kaggle.com")), "Kaggle provider action should open its destination");

    // Cloud Lab: exercise notebook actions and all runtime controls in disconnected mode.
    await page.goto(base + "/cloud-lab.html");
    await page.locator("#add").click();
    assert.equal(await page.locator("#cells .cell").count(), 2, "Cloud Lab add-cell action should work");
    await page.locator("#save").click();
    assert.match(await page.locator("#message").innerText(), /சேமிக்கப்பட்டது/, "Cloud Lab draft save should report success");
    const cloudDownload = page.waitForEvent("download");
    await page.locator("#export").click();
    assert.match((await cloudDownload).suggestedFilename(), /\.ipynb$/, "Cloud Lab export should download an ipynb");
    await page.locator("#openProvider").click();

    const runtimeActions = [
      "connectRuntime",
      "refreshRuntime",
      "startTraining",
      "stopTraining",
      "loadVersions",
      "runQAEvaluation",
      "scanDataQuality",
      "runEval",
      "refreshMetrics",
    ];
    for (const id of runtimeActions) {
      await page.locator("#" + id).click();
      await page.waitForTimeout(30);
    }
    assert.ok(await page.locator("#runtimeOutput").innerText() || await page.locator("#qaRuntimeOutput").innerText(),
      "Runtime actions should show a clear status/error when no runtime is configured");

    assert.deepEqual(pageErrors, [], "Browser pages should not produce uncaught JavaScript errors");
    process.stdout.write(
      "Browser smoke tests passed: homepage tabs, Training Lab actions, Cloud Lab notebook actions, " +
      "all disconnected-runtime controls, and zero uncaught page errors.\n"
    );
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
})().catch((error) => {
  process.stderr.write((error && error.stack) || String(error));
  process.exitCode = 1;
});
