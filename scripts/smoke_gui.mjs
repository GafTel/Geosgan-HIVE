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
  await page.getByLabel("Agent", { exact: true }).selectOption("researcher");
  await page.getByLabel("Task for the agent team").fill("Offline manual agent smoke test");
  await page.getByRole("button", { name: "Run task" }).click();
  await page.locator("#run-detail").getByText("agent says ok").waitFor({ timeout: 15_000 });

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


  await page.getByRole("button", { name: "Memory", exact: true }).click();
  await page.getByLabel("Memory text").fill("An offline workspace memory.");
  await page.getByRole("button", { name: "Save memory" }).click();
  await page.locator("#memory-list").getByText("An offline workspace memory.").waitFor();

  if (process.env.HIVE_GUI_SCREENSHOT) {
    await page.screenshot({ path: process.env.HIVE_GUI_SCREENSHOT, fullPage: true });
  }
  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) {
    throw new Error("The mobile layout overflows horizontally");
  }
  await page.getByRole("button", { name: "Lock", exact: true }).click();
  await page.getByRole("heading", { name: "Unlock your workspace" }).waitFor();
  if (await page.evaluate(() => localStorage.length || sessionStorage.length)) {
    throw new Error("The workspace should keep credentials out of browser storage");
  }
  if (errors.length) throw new Error(errors.join("\n"));
  console.log("Chromium GUI smoke passed at desktop and mobile viewport widths.");
} finally {
  await browser.close();
}
