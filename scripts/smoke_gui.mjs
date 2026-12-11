import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");

const url = new URL(process.env.HIVE_GUI_URL);
if (!["127.0.0.1", "localhost"].includes(url.hostname) || url.protocol !== "http:") {
  throw new Error("GUI smoke requires an HTTP loopback origin");
}
const token = process.env.HIVE_GUI_CLIENT_TOKEN;
if (!token) throw new Error("HIVE_GUI_CLIENT_TOKEN is required");
const browser = await chromium.launch({
  executablePath: process.env.HIVE_CHROMIUM || undefined,
  headless: true,
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.route("**/*", (route) => {
    if (new URL(route.request().url()).origin === url.origin) return route.continue();
    errors.push("A non-loopback request was attempted");
    return route.abort();
  });
  await page.goto(url.href);
  await page.getByLabel("Local API token").fill(token);
  await page.getByRole("button", { name: "Unlock", exact: true }).click();
  const runStart = performance.now();
  await page.getByLabel("Task for the agent team").fill("Offline workspace smoke test");
  await page.getByRole("button", { name: "Run task" }).click();
  await page.locator("#run-detail").getByText("e2e done").waitFor({ timeout: 15_000 });
  console.log(`Scripted browser run round trip: ${Math.round(performance.now() - runStart)} ms`);
  await page.getByLabel("Model", { exact: true }).waitFor({ state: "hidden" });
  await page.getByLabel("Agent", { exact: true }).selectOption("researcher");
  await page.getByLabel("Model", { exact: true }).selectOption("ollama/offline-first");
  await page.getByLabel("Task for the agent team").fill("Offline manual agent smoke test");
  const [manual] = await Promise.all([
    page.waitForRequest(request => request.method() === "POST"
      && new URL(request.url()).pathname === "/v1/runs"),
    page.getByRole("button", { name: "Run task" }).click(),
  ]);
  if (manual.postDataJSON().model !== "ollama/offline-first") {
    throw new Error("The run did not submit the selected local model.");
  }
  await page.locator("#run-detail").getByText("agent says ok").waitFor({ timeout: 15_000 });

  await page.getByRole("button", { name: "Offline suspended run", exact: true }).click();
  const suspendedRun = page.locator("#run-detail");
  await suspendedRun.getByText("Waiting for an eligible provider.").waitFor();
  await suspendedRun.getByText("Retry eligible at: 2099-01-01T00:00:00+00:00").waitFor();
  await suspendedRun.getByText("Wait deadline: 2099-01-02T00:00:00+00:00").waitFor();
  await suspendedRun.getByRole("button", { name: "Cancel run" }).click();
  await suspendedRun.getByText("cancelled", { exact: true }).waitFor();

  await page.getByLabel("Agent", { exact: true }).selectOption("");
  await page.getByLabel("Task for the agent team").fill("Offline manual pause");
  await page.getByRole("button", { name: "Run task" }).click();
  const pausedRun = page.locator("#run-detail");
  await pausedRun.getByRole("button", { name: "Pause run", exact: true }).click();
  await pausedRun.getByText("paused", { exact: true }).waitFor();
  await pausedRun.getByRole("button", { name: "Resume run", exact: true })
    .waitFor({ state: "hidden" });

  await page.getByRole("button", { name: "Projects", exact: true }).click();
  await page.getByLabel("Project name").fill("Offline smoke project");
  await page.getByRole("button", { name: "Create project" }).click();
  await page.locator("#project-list").getByText("Offline smoke project").waitFor();

  await page.getByRole("button", { name: "Conversations", exact: true }).click();
  await page.getByLabel("Conversation name").fill("Offline smoke conversation");
  await page.getByRole("button", { name: "Create conversation" }).click();
  await page.getByLabel("Message", { exact: true }).fill("An offline conversation note.");
  await page.getByRole("button", { name: "Add note" }).click();
  await page.locator("#conversation-history").getByText("An offline conversation note.").waitFor();
  await page.getByLabel("Message", { exact: true }).fill("An offline durable turn.");
  await page.getByRole("button", { name: "Run turn" }).click();
  await page.locator("#run-detail").getByText("e2e done").waitFor({ timeout: 15_000 });
  await page.getByRole("button", { name: "Conversations", exact: true }).click();
  await page.locator("#conversation-history").getByText("An offline durable turn.").waitFor();
  await page.locator("#conversation-history").getByText("e2e done").waitFor();

  await page.getByLabel("File (up to 256 KiB)").setInputFiles({
    name: "offline.txt", mimeType: "text/plain", buffer: Buffer.from("private offline attachment"),
  });
  await page.getByRole("button", { name: "Attach file" }).click();
  const attachment = page.locator("#attachment-list").getByRole("listitem").filter({
    hasText: "offline.txt",
  });
  await attachment.waitFor();
  const downloaded = page.waitForEvent("download");
  await attachment.getByRole("button", { name: "Download" }).click();
  const file = await downloaded;
  if (file.suggestedFilename() !== "offline.txt") throw new Error("Unexpected attachment filename");
  page.once("dialog", dialog => dialog.accept());
  await attachment.getByRole("button", { name: "Remove" }).click();
  await page.locator("#attachment-list").getByText("No files attached.").waitFor();


  await page.getByRole("button", { name: "Memory", exact: true }).click();
  await page.getByLabel("Memory text").fill("An offline workspace memory.");
  await page.getByRole("button", { name: "Save memory" }).click();
  await page.locator("#memory-list").getByText("An offline workspace memory.").waitFor();

  const memoryList = page.locator("#memory-list");
  await memoryList.getByText("Edit memory", { exact: true }).click();
  await memoryList.getByLabel("Edit memory text").fill("Revised offline memory.");
  await memoryList.getByRole("button", { name: "Save changes" }).click();
  await memoryList.getByText("Revised offline memory.", { exact: true }).waitFor();
  const searchResults = page.getByRole("list", { name: "Search results" });
  await page.getByLabel("Search selected scope").fill("Revised");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await searchResults.getByText("Revised offline memory.", { exact: true }).waitFor();
  const memoryScope = page.locator("#memory-project");
  await memoryScope.selectOption({ label: "Offline smoke project" });
  await searchResults.waitFor({ state: "hidden" });
  await page.getByLabel("Search selected scope").fill("Revised");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await searchResults.getByText("No matches in this scope.", { exact: true }).waitFor();
  await memoryScope.selectOption({ label: "Personal" });
  await memoryList.getByText("Revised offline memory.", { exact: true }).waitFor();


  if (await page.getByLabel("Memory transfer file").isVisible()) {
    throw new Error("A regular client can see the operator import form");
  }
  const exported = page.waitForEvent("download");
  await memoryList.getByRole("button", { name: "Export", exact: true }).click();
  const exportedFile = await (await exported).path();

  await page.clock.install({ time: new Date() });
  const sensitivePanel = page.locator("#sensitive-notes");
  await sensitivePanel.locator("summary").click();
  await page.getByLabel("Personal note", { exact: true }).fill("Private smoke note");
  await page.getByLabel("I agree to store this note in local plaintext until expiry.").check();
  await page.getByRole("button", { name: "Save sensitive note" }).click();
  await page.getByRole("status").getByText(/Sensitive note saved/).waitFor();
  const sensitiveResult = page.locator("#sensitive-note-result");
  await sensitiveResult.waitFor({ state: "hidden" });
  await page.getByRole("button", { name: "Show sensitive note" }).click();
  await sensitiveResult.waitFor();
  if (await sensitiveResult.textContent() !== "Private smoke note") {
    throw new Error("The note was not shown on explicit request");
  }
  await page.getByRole("button", { name: "Hide note", exact: true }).click();
  await sensitiveResult.waitFor({ state: "hidden" });
  if (await sensitiveResult.textContent()) throw new Error("Hidden note content remained in DOM");
  await page.getByRole("button", { name: "Show sensitive note" }).click();
  await sensitiveResult.waitFor();
  await page.clock.fastForward(3605_000);
  await sensitiveResult.waitFor({ state: "hidden" });
  if (await sensitiveResult.textContent()) throw new Error("Expired note content remained in DOM");
  await page.clock.setSystemTime(new Date());
  await page.getByRole("button", { name: "Show sensitive note" }).click();
  await sensitiveResult.waitFor();
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Forget note", exact: true }).click();
  await page.getByRole("status").getByText("Sensitive note forgotten.").waitFor();
  await sensitiveResult.waitFor({ state: "hidden" });

  if (process.env.HIVE_GUI_SCREENSHOT) {
    await page.screenshot({ path: process.env.HIVE_GUI_SCREENSHOT, fullPage: true });
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const view of ["Memory", "Conversations", "Runs"]) {
    await page.getByRole("button", { name: view, exact: true }).click();
    const overflow = await page.evaluate(() => {
      const viewport = document.documentElement.clientWidth;
      const width = document.documentElement.scrollWidth;
      const elements = [...document.querySelectorAll("body *")]
        .filter(node => node.getClientRects().length && node.getBoundingClientRect().right > viewport)
        .slice(0, 12).map(node => node.id || node.tagName);
      if (width <= viewport && !elements.length) return null;
      const controls = [...document.querySelectorAll("body, main, aside, section, form, select")]
        .filter(node => node.getClientRects().length)
        .map(node => ({
          name: node.id || node.tagName,
          width: node.clientWidth,
          scroll: node.scrollWidth,
          right: Math.round(node.getBoundingClientRect().right),
        }));
      return {
        viewport, width, elements, controls, inner: window.innerWidth,
        visual: window.visualViewport?.width, scale: window.visualViewport?.scale,
      };
    });
    if (overflow) throw new Error(`The mobile ${view} layout overflows: ${JSON.stringify(overflow)}`);
  }
  await page.setViewportSize({ width: 320, height: 844 });
  const navOverflow = await page.getByRole("navigation", { name: "Workspace sections" })
    .evaluate(node => node.scrollWidth > node.clientWidth);
  if (navOverflow) throw new Error("The narrow workspace navigation overflows");
  // Hold a response after headers to cover a lock during asynchronous body decoding.
  await page.evaluate(() => {
    const json = Response.prototype.json;
    Response.prototype.json = function (...args) {
      const result = json.apply(this, args);
      if (new URL(this.url).pathname !== "/v1/projects") return result;
      Response.prototype.json = json;
      return result.then(data => new Promise(resolve => {
        window.releaseProjectBody = () => resolve(data);
      }));
    };
  });
  await page.getByRole("button", { name: "Conversations", exact: true }).click();
  await page.waitForFunction(() => typeof window.releaseProjectBody === "function");
  await page.getByRole("button", { name: "Lock", exact: true }).click();
  await page.getByRole("heading", { name: "Unlock your workspace" }).waitFor();
  if (await page.evaluate(() => localStorage.length || sessionStorage.length)) {
    throw new Error("The workspace should keep credentials out of browser storage");
  }
  const operatorToken = page.getByLabel("Local API token");
  await operatorToken.click();
  await operatorToken.fill(process.env.HIVE_GUI_OPERATOR_TOKEN);
  await page.evaluate(async () => {
    window.releaseProjectBody();
    delete window.releaseProjectBody;
    await new Promise(resolve => setTimeout(resolve, 0));
  });
  if (await page.locator("#conversation-project option").count()) {
    throw new Error("An old project response populated the locked workspace.");
  }
  if (await operatorToken.inputValue() !== process.env.HIVE_GUI_OPERATOR_TOKEN) {
    throw new Error("The operator token input did not receive the complete value.");
  }
  const [capabilities] = await Promise.all([
    page.waitForResponse(response => response.url() === new URL("/v1/capabilities", url).href,
      { timeout: 5000 }),
    operatorToken.press("Enter"),
  ]);
  if (!capabilities.ok() || !(await capabilities.json()).operator) {
    throw new Error(`Operator unlock failed (capabilities HTTP ${capabilities.status()}).`);
  }
  await page.getByRole("button", { name: "Memory", exact: true }).click();
  await memoryList.locator("li").first().waitFor();
  const importedText = memoryList.getByText("Revised offline memory.", { exact: true });
  const existing = await importedText.count();
  await page.getByLabel("Memory transfer file").setInputFiles(exportedFile);
  await page.getByRole("button", { name: "Import into selected scope" }).click();
  await page.getByRole("status").getByText("Memory transfer accepted.").waitFor();
  if (await importedText.count() !== existing + 1) {
    throw new Error("The new operator-owned memory does not match the exported text");
  }
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("heading", { name: "Provider policy and local quotas" }).waitFor();
  await page.locator("#provider-models").getByRole("listitem").filter({
    hasText: "ollama/offline-first",
  }).getByText("Eligible profile", { exact: true }).waitFor();
  await page.locator("#provider-quotas").getByText("No quota windows recorded.").waitFor();
  await page.getByRole("button", { name: "Runs", exact: true }).click();
  await page.getByRole("button", { name: "Offline recoverable run", exact: true }).click();
  const recoveredRun = page.locator("#run-detail");
  await recoveredRun.getByRole("button", { name: "Resume run", exact: true }).click();
  await recoveredRun.getByText("e2e done", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Offline manual pause", exact: true }).click();
  await page.locator("#run-detail").getByRole("button", { name: "Resume run", exact: true }).click();
  await page.locator("#run-detail").getByText("e2e done", { exact: true }).waitFor();
  if (errors.length) throw new Error(errors.join("\n"));
  console.log("Chromium GUI smoke passed at desktop and mobile viewport widths.");
} finally {
  await browser.close();
}
