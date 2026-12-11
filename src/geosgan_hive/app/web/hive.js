"use strict";

const byId = (id) => document.getElementById(id);
const ui = { token: "", generation: 0, view: "runs", run: null, runInspection: 0, timer: null,
  conversation: null, pendingTurn: null, memorySearch: 0, sensitiveNoteRequest: 0, shownSensitiveNote: null, sensitiveNoteTimer: null, cursor: 0, capabilities: null };
const liveStates = new Set(["queued", "running", "waiting_for_provider", "ready_to_resume", "paused"]);
const suspendedStates = new Set(["waiting_for_provider", "ready_to_resume", "paused"]);

function announce(message = "") { byId("status").textContent = message; }

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value ?? "";
  return node;
}

function action(label, callback, quiet = true) {
  const button = element("button", label);
  button.type = "button";
  if (quiet) button.className = "quiet";
  button.addEventListener("click", () => work(button, callback));
  return button;
}

function row(title, ...children) {
  const item = element("li");
  item.append(element("strong", title), ...children);
  return item;
}

function list(id, items, fallback) {
  byId(id).replaceChildren(...(items.length ? items : [element("li", fallback)]));
}

async function request(path, { method = "GET", data, blob = false, file } = {}) {
  const generation = ui.generation;
  if (!ui.token) throw new DOMException("Workspace locked", "AbortError");
  const response = await fetch(path, {
    method,
    headers: {
      "Authorization": `Bearer ${ui.token}`,
      ...(file ? { "Content-Type": "application/octet-stream" } :
        data === undefined ? {} : { "Content-Type": "application/json" })
    },
    body: file ?? (data === undefined ? undefined : JSON.stringify(data)),
    cache: "no-store",
    credentials: "omit",
    redirect: "error"
  });
  if (generation !== ui.generation) throw new DOMException("Session changed", "AbortError");
  if (response.status === 401) {
    lock();
    throw new Error("The token was refused. Unlock with a valid local token.");
  }
  if (!response.ok) {
    if (response.status === 403) throw new Error("Your token cannot perform this action.");
    if (response.status === 404) {
      throw Object.assign(new Error("This item is unavailable."), { status: 404 });
    }
    if (response.status === 409) throw new Error("The item changed or cannot be updated.");
    throw new Error(`The local API returned ${response.status}.`);
  }
  if (response.status === 204) return null;
  const result = await (blob ? response.blob() : response.json());
  if (generation !== ui.generation) throw new DOMException("Session changed", "AbortError");
  return result;
}

async function work(button, callback) {
  if (button) button.disabled = true;
  try {
    announce();
    await callback();
  } catch (error) {
    if (error.name !== "AbortError") announce(error.message || "The local request failed.");
  } finally {
    if (button) button.disabled = false;
  }
}

function lock() {
  clearTimeout(ui.timer);
  ui.token = "";
  ui.generation += 1;
  ui.run = null;
  ui.conversation = null;
  ui.pendingTurn = null;
  clearMemorySearch();
  resetSensitiveNotes();
  ui.capabilities = null;
  for (const id of ["run-list", "run-events", "run-artifacts", "project-list",
    "conversation-list", "conversation-history", "attachment-list", "memory-list", "approval-list", "agent-list",
    "provider-models", "provider-quotas"]) {
    byId(id).replaceChildren();
  }
  byId("run-detail").textContent = "Select a run.";
  byId("usage").textContent = "";
  byId("resources").replaceChildren();
  byId("provider-status").hidden = true;
  for (const id of ["conversation-project", "memory-project", "run-agent", "run-model"]) {
    byId(id).replaceChildren();
  }
  byId("append-message").hidden = true;
  byId("attachments").hidden = true;
  byId("import-memory").hidden = true;
  byId("more-history").hidden = true;
  document.querySelectorAll("form").forEach((form) => form.reset());
  byId("workspace").hidden = true;
  byId("lock").hidden = true;
  byId("unlock").hidden = false;
  byId("policy").textContent = "Local workspace";
  announce();
  byId("token").focus();
}

async function selectView(view) {
  if (ui.view === "memories" && view !== "memories") {
    clearMemorySearch();
    resetSensitiveNotes();
  }
  ui.view = view;
  clearTimeout(ui.timer);
  document.querySelectorAll("[data-view]").forEach((button) => {
    const active = button.dataset.view === view;
    byId(button.dataset.view).hidden = !active;
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (view === "runs") {
    await refreshRuns();
    if (ui.run) await inspectRun(ui.run);
  } else if (view === "projects") await refreshProjects();
  else if (view === "conversations") {
    await refreshProjects();
    await refreshConversations();
    if (ui.conversation) await loadHistory(ui.conversation, false);
  } else if (view === "memories") {
    await refreshProjects();
    await refreshMemory();
  } else if (view === "approvals") await refreshApprovals();
  else if (view === "settings") await refreshSettings();
}

async function refreshRuns() {
  const data = await request("/v1/runs");
  list("run-list", data.runs.map((run) => {
    const button = action((run.task ?? run.run_id).slice(0, 100), () => inspectRun(run.run_id));
    const item = row(run.state);
    const summary = element("p");
    summary.append(button);
    item.append(summary);
    return item;
  }), "No runs yet.");
}

async function inspectRun(runId) {
  clearTimeout(ui.timer);
  if (ui.run !== runId) {
    byId("run-detail").textContent = "Loading run…";
    byId("run-events").replaceChildren();
    byId("run-artifacts").replaceChildren();
  }
  ui.run = runId;
  const inspection = ++ui.runInspection;
  const id = encodeURIComponent(runId);
  const run = await request(`/v1/runs/${id}`);
  if (inspection !== ui.runInspection || ui.view !== "runs") return;
  const detail = byId("run-detail");
  detail.replaceChildren(
    element("strong", run.state),
    element("p", run.task || run.run_id),
    element("pre", run.result ?? run.error ?? ""),
  );
  if (liveStates.has(run.state)) {
    if (suspendedStates.has(run.state)) {
      const status = run.state === "waiting_for_provider"
        ? "Waiting for an eligible provider." : run.state === "paused"
          ? "Paused. An operator can resume this run." : "Ready for operator recovery.";
      detail.append(element("p", status));
      if (run.next_attempt_at) detail.append(element("p", `Retry eligible at: ${run.next_attempt_at}`));
      if (run.deadline_at) detail.append(element("p", `Wait deadline: ${run.deadline_at}`));
      if (run.recovery_pending) detail.append(element("p", "Recovery queued."));
      if (run.recovery_available) detail.append(action("Resume run", async () => {
        await request(`/v1/runs/${id}/resume`, { method: "POST",
          data: { lease_generation: run.lease_generation } });
        if (ui.run === runId && ui.view === "runs") await inspectRun(runId);
      }));
    }
    if (run.pause_pending) detail.append(element("p", "Pause requested."));
    if (run.pause_available) detail.append(action("Pause run", async () => {
      await request(`/v1/runs/${id}/pause`, { method: "POST",
        data: { lease_generation: run.lease_generation } });
      if (ui.run === runId && ui.view === "runs") await inspectRun(runId);
    }));
    detail.append(action("Cancel run", async () => {
      await request(`/v1/runs/${id}/cancel`, { method: "POST" });
      if (ui.run === runId && ui.view === "runs") {
        await inspectRun(runId);
        await refreshRuns();
      }
    }));
    ui.timer = setTimeout(() => work(null, () => inspectRun(runId)), 2300);
  } else {
    const results = await Promise.all([
      request(`/v1/runs/${id}/events?limit=20`),
      request(`/v1/sources?run_id=${id}`)
    ]);
    if (inspection !== ui.runInspection || ui.view !== "runs") return;
    list("run-events", results[0].events.map((event) => row(event.type)), "No recorded events.");
    list("run-artifacts", results[1].sources.map((source) => {
      const item = row(source.source_type, element("p", source.locator));
      if (source.locator?.startsWith("workspace://") && !source.expired) {
        item.append(action("Download", () => download(
          `/v1/sources/${encodeURIComponent(source.source_id)}/download`, "hive-artifact"
        )));
      }
      return item;
    }), "No registered artifacts.");
  }
}

async function download(path, filename, data) {
  const blob = await request(path, { method: data ? "POST" : "GET", data, blob: true });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function manageArchived(kind, record, id, refresh) {
  const operation = record.status === "archived" ? "delete" : "archive";
  const label = operation === "delete" ? "Delete" : "Archive";
  return action(label, async () => {
    if (!window.confirm(`${label} "${record.title}"?`)) return;
    await request(`/v1/${kind}/${encodeURIComponent(id)}/disposal`, {
      method: "POST", data: { action: operation, revision: record.revision }
    });
    await refresh();
  });
}

async function refreshProjects() {
  const projects = await request("/v1/projects?include_archived=true");
  list("project-list", projects.map((project) => row(project.title,
    element("p", project.description || project.status),
    manageArchived("projects", project, project.project_id, refreshProjects))), "No projects yet.");
  for (const id of ["conversation-project", "memory-project"]) {
    const select = byId(id);
    const previous = select.value;
    select.replaceChildren(new Option("Personal", ""),
      ...projects.filter((project) => project.status !== "archived")
        .map((project) => new Option(project.title, project.project_id)));
    if ([...select.options].some((option) => option.value === previous)) select.value = previous;
  }
}

async function refreshConversations() {
  const conversations = await request("/v1/conversations?include_archived=true");
  list("conversation-list", conversations.map((item) => {
    const entry = element("li");
    entry.append(action(item.title, () => loadHistory(item.conversation_id, false)),
      manageArchived("conversations", item, item.conversation_id, refreshConversations));
    return entry;
  }), "No conversations yet.");
}

async function loadHistory(conversationId, next) {
  if (!next) {
    if (ui.conversation !== conversationId) byId("note").value = "";
    ui.conversation = conversationId;
    ui.cursor = 0;
    byId("conversation-history").replaceChildren();
    byId("attachments").hidden = true;
    byId("upload-attachment").reset();
    byId("attachment-list").replaceChildren();
    byId("append-message").hidden = true;
  }
  const id = encodeURIComponent(conversationId);
  const history = await request(`/v1/conversations/${id}/messages?after_seq=${ui.cursor}`);
  if (ui.conversation !== conversationId) return;
  byId("conversation-history").append(...history.messages.map((message) =>
    row(message.role, element("pre", message.content))));
  ui.cursor = history.next_after_seq;
  byId("more-history").hidden = !history.has_more;
  byId("append-message").hidden = ui.capabilities.operator;
  if (!next && !ui.capabilities.operator) await refreshAttachments(conversationId);
}

async function refreshAttachments(conversationId) {
  const path = `/v1/conversations/${encodeURIComponent(conversationId)}/attachments`;
  let result;
  try {
    result = await request(path);
  } catch (error) {
    if (error.status === 404) return;
    throw error;
  }
  if (ui.conversation !== conversationId) return;
  byId("attachments").hidden = false;
  byId("upload-attachment").hidden = !result.writable;
  list("attachment-list", result.items.map((file) => {
    const url = `${path}/${encodeURIComponent(file.attachment_id)}`;
    const item = row(file.name, element("p", `${file.size} bytes`));
    const controls = element("div");
    controls.className = "actions";
    controls.append(action("Download", () => download(url, file.name)),
      action("Remove", async () => {
        if (!window.confirm("Remove this attachment from the conversation?")) return;
        await request(url, { method: "DELETE" });
        if (ui.conversation === conversationId) await refreshAttachments(conversationId);
      }));
    item.append(controls);
    return item;
  }), "No files attached.");
}

function clearMemorySearch() {
  ui.memorySearch += 1;
  byId("search-memory").reset();
  byId("memory-search-results").replaceChildren();
  byId("memory-search-results").hidden = true;
}

function hideSensitiveNote() {
  ui.sensitiveNoteRequest += 1;
  clearTimeout(ui.sensitiveNoteTimer);
  ui.sensitiveNoteTimer = null;
  ui.shownSensitiveNote = null;
  byId("forget-sensitive-note").hidden = true;
  const output = byId("sensitive-note-result");
  output.replaceChildren();
  output.hidden = true;
}

function resetSensitiveNotes() {
  hideSensitiveNote();
  byId("create-sensitive-note").reset();
  byId("inspect-sensitive-note").reset();
  byId("sensitive-notes").open = false;
  byId("sensitive-notes").hidden = true;
}

async function refreshMemory() {
  clearMemorySearch();
  byId("import-memory").hidden = !ui.capabilities.operator;
  byId("sensitive-notes").hidden = !ui.capabilities.sensitive_notes_enabled;
  const project = byId("memory-project").value;
  const memories = await request("/v1/memories" +
    (project ? `?project_id=${encodeURIComponent(project)}` : ""));
  list("memory-list", memories.map((memory) => {
    const id = encodeURIComponent(memory.memory_id);
    const item = row(memory.memory_type, element("pre", memory.content));
    const controls = element("div");
    controls.className = "actions";
    controls.append(
      action("Export", () => download("/v1/memories/export", "hive-memory.json", {
        ids: [memory.memory_id]
      })),
      action("Forget", async () => {
        if (!window.confirm(
          "Remove this memory, its live revision history, and affected content in dependent summaries?"
        )) return;
        await request(`/v1/memories/${id}/transition`, {
          method: "POST", data: { revision: memory.revision, target: "forget" }
        });
        await refreshMemory();
      })
    );
    if (memory.state === "active" && memory.sensitivity === "internal"
        && typeof memory.content === "string") {
      const editor = element("details");
      const form = element("form");
      const label = element("label", "Edit memory text");
      const input = element("textarea");
      input.id = `edit-${memory.memory_id}`;
      input.rows = 3;
      input.maxLength = 4000;
      input.required = true;
      input.value = memory.content;
      label.htmlFor = input.id;
      const save = element("button", "Save changes");
      save.type = "submit";
      form.append(label, input, save);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        work(save, async () => {
          await request(`/v1/memories/${id}`, { method: "PATCH", data: {
            revision: memory.revision, content: input.value
          } });
          await refreshMemory();
        });
      });
      editor.append(element("summary", "Edit memory"), form);
      item.append(editor);
    }
    item.append(controls);
    return item;
  }), "No memories in this scope.");
}

async function refreshApprovals() {
  if (!ui.capabilities.operator && !ui.run) {
    list("approval-list", [], "Select a run to see its approvals.");
    return;
  }
  const suffix = ui.capabilities.operator ? "" : `?run_id=${encodeURIComponent(ui.run)}`;
  const result = await request("/v1/approvals" + suffix);
  list("approval-list", result.approvals.map((approval) => {
    const item = row(`${approval.tool} · ${approval.status}`,
      element("p", approval.operation ?? ""), element("pre", approval.preview ?? ""),
      element("p", approval.args_sha256 ? `Arguments SHA-256: ${approval.args_sha256}` : ""));
    if (ui.capabilities.operator && approval.status === "pending") {
      const controls = element("div");
      controls.className = "actions";
      for (const decision of ["approve", "deny"]) {
        controls.append(action(decision === "approve" ? "Approve" : "Deny", async () => {
          await request(`/v1/approvals/${encodeURIComponent(approval.approval_id)}/decision`, {
            method: "POST", data: { decision }
          });
          await refreshApprovals();
        }));
      }
      item.append(controls);
    }
    return item;
  }), "No approval requests.");
}

async function refreshProviders() {
  const snapshot = await request("/v1/providers");
  list("provider-models", snapshot.models.map((model) =>
    row(model.id, element("p", model.profile_eligible === null ? "Custom policy" :
      model.profile_eligible ? "Eligible profile" : "Blocked by profile policy"))
  ), "No provider profiles configured.");
  list("provider-quotas", snapshot.local_quotas.map((account) =>
    row(account.provider, element("p", account.models.join(", ")),
      ...account.windows.map((quota) => element("p",
        `${quota.kind} per ${quota.period}: ${quota.used} of ${quota.limit} reserved, ` +
        `${quota.remaining} remaining since ${quota.window_start}`)),
      ...(!account.windows.length ? [element("p", "No quota windows recorded.")] : []))
  ), "No local quota pools configured.");
  byId("provider-status").hidden = false;
}

async function refreshSettings() {
  const { supervisor, agents, operator, resource_profile: profile } = ui.capabilities;
  list("agent-list", [supervisor, ...agents].map((agent) =>
    row(agent.name, element("p", agent.model))), "No agents configured.");
  const suffix = operator ? "" : (ui.run ? `?run_id=${encodeURIComponent(ui.run)}` : null);
  const usage = suffix === null ? null : await request("/v1/usage" + suffix);
  const resources = operator ? await request("/v1/resources") : null;
  const mib = (bytes) => bytes === null ? "Unavailable on this host" :
    `${(bytes / 1048576).toFixed(2)} MiB`;
  byId("resources").replaceChildren(...(resources ? [
    element("dt", "Active runs"), element("dd", resources.running),
    element("dt", "Queued runs"), element("dd", resources.pending),
    element("dt", "Database and sidecar files"), element("dd", mib(resources.storage_bytes)),
    element("dt", "Application resident memory"), element("dd", mib(resources.application_rss_bytes)),
    element("dt", "Application CPU time"), element("dd", `${resources.application_cpu_seconds} s`)
  ] : [element("dd", "Operator access required.")]));
  byId("usage").textContent = `Resource profile: ${profile}\n` +
    (usage ? JSON.stringify(usage.run ?? usage.usage_by_agent, null, 2) :
      "Select a run to see its usage.");
  if (operator) await refreshProviders();
}

function onForm(id, callback) {
  byId(id).addEventListener("submit", (event) => {
    event.preventDefault();
    const submitter = event.submitter;
    work(submitter, () => callback(submitter));
  });
}

onForm("login", async () => {
  ui.token = byId("token").value.trim();
  byId("token").value = "";
  ui.generation += 1;
  ui.capabilities = await request("/v1/capabilities");
  byId("unlock").hidden = true;
  byId("workspace").hidden = false;
  byId("lock").hidden = false;
  byId("policy").textContent = ui.capabilities.zero_cost ? "Zero-cost gate active" : "Custom model policy";
  for (const view of ["projects", "conversations", "memories"]) {
    document.querySelector(`[data-view="${view}"]`).hidden = !ui.capabilities.memory_enabled;
  }
  byId("run-agent").replaceChildren(new Option("Automatic collaboration", ""),
    ...ui.capabilities.agents.map((agent) => new Option(agent.name, agent.name)));
  updateRunModels();
  await selectView("runs");
  byId("task").focus();
});
function updateRunModels() {
  const agent = byId("run-agent").value;
  const role = agent ? ui.capabilities.agents.find((item) => item.name === agent)
    : ui.capabilities.supervisor;
  const models = role.selectable_models || [];
  byId("run-model").replaceChildren(new Option("Configured default", ""),
    ...models.map((model) => new Option(model, model)));
  byId("run-model-options").hidden = !models.length;
}
byId("run-agent").addEventListener("change", updateRunModels);
onForm("submit-run", async () => {
  const model = byId("run-model").value;
  const accepted = await request("/v1/runs", { method: "POST", data: {
    task: byId("task").value, agent: byId("run-agent").value || null,
    idempotency_key: crypto.randomUUID(), ...(model ? { model } : {})
  } });
  byId("task").value = "";
  await refreshRuns();
  await inspectRun(accepted.run_id);
});
onForm("create-project", async () => {
  await request("/v1/projects", { method: "POST", data: {
    title: byId("project-title").value, description: byId("project-description").value,
    settings: { memory_enabled: byId("project-memory").checked }
  } });
  byId("create-project").reset();
  await refreshProjects();
});
onForm("create-conversation", async () => {
  const item = await request("/v1/conversations", { method: "POST", data: {
    title: byId("conversation-name").value, project_id: byId("conversation-project").value || null
  } });
  byId("create-conversation").reset();
  await refreshConversations();
  await loadHistory(item.conversation_id, false);
});
onForm("upload-attachment", async () => {
  const conversationId = ui.conversation;
  const file = byId("attachment-file").files[0];
  if (!file || file.size < 1 || file.size > 256 * 1024) {
    throw new Error("Choose a nonempty file up to 256 KiB.");
  }
  const id = encodeURIComponent(conversationId);
  await request(`/v1/conversations/${id}/attachments?name=${encodeURIComponent(file.name)}`,
    { method: "POST", file });
  if (ui.conversation !== conversationId) return;
  byId("upload-attachment").reset();
  await refreshAttachments(conversationId);
});
onForm("append-message", async (submitter) => {
  const conversation = ui.conversation;
  const id = encodeURIComponent(conversation);
  const content = byId("note").value;
  const runTurn = submitter?.id === "run-conversation";
  let key = crypto.randomUUID();
  if (runTurn) {
    const pending = ui.pendingTurn;
    if (pending?.conversation === conversation && pending.content === content) key = pending.key;
    ui.pendingTurn = { conversation, content, key };
  }
  const accepted = await request(`/v1/conversations/${id}/${runTurn ? "turns" : "messages"}`, {
    method: "POST", data: { message: { content }, idempotency_key: key }
  });
  if (runTurn && ui.pendingTurn?.key === key) ui.pendingTurn = null;
  if (ui.conversation !== conversation || ui.view !== "conversations") return;
  if (byId("note").value === content) byId("note").value = "";
  if (runTurn) {
    ui.run = accepted.run_id;
    await selectView("runs");
  } else {
    await loadHistory(conversation, true);
  }
});
onForm("create-memory", async () => {
  await request("/v1/memories", { method: "POST", data: {
    memory_type: "semantic", content: byId("memory-content").value,
    project_id: byId("memory-project").value || null
  } });
  byId("memory-content").value = "";
  await refreshMemory();
});
onForm("search-memory", async () => {
  const project = byId("memory-project").value;
  const text = byId("memory-query").value.trim();
  if (!text || new TextEncoder().encode(text).length > 256) {
    throw new Error("Enter a search term of up to 256 bytes.");
  }
  const search = ++ui.memorySearch;
  byId("memory-search-results").hidden = true;
  byId("memory-search-results").replaceChildren();
  const suffix = project ? `?project_id=${encodeURIComponent(project)}` : "";
  const result = await request(`/v1/memories/search${suffix}`, { method: "POST", data: { text } });
  if (search !== ui.memorySearch || ui.view !== "memories") return;
  list("memory-search-results", result.candidates.map((memory) =>
    row(memory.memory_type, element("pre", memory.content))), "No matches in this scope.");
  byId("memory-search-results").hidden = false;
  announce(result.diagnostics.deadline_hit ? "Search reached its time limit." :
    `${result.candidates.length} results shown.`);
});
onForm("import-memory", async () => {
  const file = byId("memory-transfer").files[0];
  const limit = ui.capabilities.memory_import_max_bytes;
  if (!file || file.size < 1 || file.size > limit) {
    throw new Error(`Choose a nonempty memory transfer file up to ${limit} bytes.`);
  }
  const project = byId("memory-project").value;
  const suffix = project ? `?project_id=${encodeURIComponent(project)}` : "";
  await request(`/v1/memories/import${suffix}`, { method: "POST", file });
  byId("import-memory").reset();
  if (ui.view === "memories") await refreshMemory();
  announce("Memory transfer accepted.");
});
onForm("create-sensitive-note", async () => {
  const panel = byId("sensitive-notes");
  if (!byId("sensitive-note-consent").checked) return;
  hideSensitiveNote();
  const record = await request("/v1/memories/sensitive", { method: "POST", data: {
    content: byId("sensitive-note-content").value,
    ttl_seconds: Number(byId("sensitive-note-ttl").value),
    consent: "store-local-plaintext-until-expiry"
  } });
  byId("create-sensitive-note").reset();
  if (ui.view === "memories" && panel.open) byId("sensitive-note-id").value = record.memory_id;
  announce(`Sensitive note saved. Keep this ID for later access: ${record.memory_id}`);
});
onForm("inspect-sensitive-note", async () => {
  hideSensitiveNote();
  const attempt = ui.sensitiveNoteRequest;
  const id = encodeURIComponent(byId("sensitive-note-id").value.trim());
  const record = await request(`/v1/memories/sensitive/${id}`);
  const panel = byId("sensitive-notes");
  if (ui.view !== "memories" || !panel.open || attempt !== ui.sensitiveNoteRequest) return;
  const remaining = Date.parse(record.expires_at) - Date.now();
  if (!Number.isFinite(remaining) || remaining <= 0) throw new Error("This note has expired.");
  ui.sensitiveNoteTimer = setTimeout(hideSensitiveNote, remaining);
  const output = byId("sensitive-note-result");
  output.textContent = record.content;
  output.hidden = false;
  ui.shownSensitiveNote = { id: record.memory_id, revision: record.revision };
  byId("forget-sensitive-note").hidden = false;
  output.focus();
});
byId("hide-sensitive-note").addEventListener("click", hideSensitiveNote);
byId("sensitive-note-id").addEventListener("input", hideSensitiveNote);
byId("sensitive-notes").addEventListener("toggle", () => {
  if (!byId("sensitive-notes").open) {
    hideSensitiveNote();
    byId("create-sensitive-note").reset();
    byId("inspect-sensitive-note").reset();
  }
});
byId("forget-sensitive-note").addEventListener("click", event => work(event.currentTarget, async () => {
  const note = ui.shownSensitiveNote;
  if (!note || !window.confirm("Forget this sensitive note?")) return;
  await request(`/v1/memories/${encodeURIComponent(note.id)}/transition`, {
    method: "POST", data: { revision: note.revision, target: "forget" }
  });
  if (ui.shownSensitiveNote === note) hideSensitiveNote();
  announce("Sensitive note forgotten.");
}));
byId("lock").addEventListener("click", lock);
byId("more-history").addEventListener("click", () => work(null,
  () => loadHistory(ui.conversation, true)));
byId("memory-project").addEventListener("change", () => work(null, refreshMemory));
document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click",
  () => work(button, () => selectView(button.dataset.view))));
