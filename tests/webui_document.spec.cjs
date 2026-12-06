// CPU-only browser fixture. Run with Playwright installed:
// ARGUS_TEST_CHROMIUM=/usr/bin/chromium node --test tests/webui_document.spec.cjs
const assert = require("node:assert/strict");
const path = require("node:path");
const test = require("node:test");
const fs = require("node:fs");
const { chromium } = require("playwright");
const assets = path.join(__dirname, "../rust/crates/argusd/assets");
const origin = "http://127.0.0.1:48127";
const pause = () => new Promise((r) => setTimeout(r, 10));

test("Attach keeps the file, conversation and excerpts local to the owning chat", async () => {
  const browser = await chromium.launch({
    executablePath: process.env.ARGUS_TEST_CHROMIUM || undefined,
    args: ["--no-sandbox"],
  });
  try {
    const page = await browser.newPage();
    const requests = [];
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      assert.equal(url.origin, origin);
      if (url.pathname === "/") {
        await route.fulfill({ contentType: "text/html", body: fs.readFileSync(path.join(assets, "index.html")) });
      } else if (url.pathname.startsWith("/static/")) {
        await route.fulfill({ contentType: "application/javascript", body: fs.readFileSync(path.join(assets, path.basename(url.pathname))) });
      } else if (url.pathname === "/api/chat") {
        const payload = route.request().postDataJSON();
        requests.push(payload);
        const text = payload.document_local ? "PRIVATE_EXCERPT" : "ordinary";
        await route.fulfill({
          contentType: "text/event-stream",
          body: "event: token\ndata: " + JSON.stringify({text}) + "\n\nevent: done\ndata: {}\n\n",
        });
      } else {
        await route.fulfill({ json: {} });
      }
    });
    await page.goto(origin);
    if (await page.locator("#web-btn").getAttribute("aria-pressed") !== "true") {
      await page.locator("#web-btn").click();
    }
    await page.locator("#img-input").setInputFiles({
      name: "fixture.docx", mimeType: "application/octet-stream", buffer: Buffer.from("in-memory mock"),
    });
    assert.equal(await page.locator("#web-btn").isDisabled(), true);
    await page.locator("#prompt").fill("PRIVATE_QUESTION");
    await page.locator("#send-btn").click();
    await page.getByText("PRIVATE_EXCERPT", { exact: true }).waitFor();
    await page.getByText("↻ Yeniden Üret", { exact: true }).waitFor();
    assert.equal(requests[0].web_search, false);
    assert.equal(requests[0].document_local, true);
    assert.equal(requests[0].document.name, "fixture.docx");
    assert.equal(Buffer.from(requests[0].document.base64, "base64").toString(), "in-memory mock");

    await page.locator("#new-chat-btn").click();
    assert.equal(await page.getByText("fixture.docx", { exact: true }).count(), 0);
    assert.equal(await page.getByText("PRIVATE_EXCERPT", { exact: true }).count(), 0);
    await page.locator("#prompt").fill("Ordinary question");
    await page.locator("#send-btn").click();
    await page.getByText("ordinary", { exact: true }).waitFor();
    assert.equal(requests[1].document, undefined);
    assert.equal(requests[1].web_search, true);
    for (let i = 0; i < 20 && await page.locator("#send-btn").getAttribute("aria-label") !== "Gönder"; i++) {
      await pause();
    }
    const stored = await page.evaluate(() => localStorage.getItem("argus_bare_chats_v2"));
    assert.doesNotMatch(stored, /PRIVATE|fixture\.docx|in-memory mock/);
    assert.match(stored, /Ordinary question/);
  } finally {
    await browser.close();
  }
});
