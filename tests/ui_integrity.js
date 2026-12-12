// Run the shipped scripts and handlers. No DOM package, sockets or real timers.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = name => fs.readFileSync(`src/civitmatrix/ui/static/${name}`, "utf8");
const html = source("index.html");
const elements = {};
const rows = [];
const sent = [];
const replies = { "/api/session": { token: "fixture" } };
const element = () => ({
  value: "", checked: false, dataset: {}, style: {}, textContent: "", options: [],
  addEventListener(type, handler) { this[type] = handler; },
  appendChild(child) { this.options.push(child); },
  querySelectorAll() { return []; }, setAttribute() {},
});
for (const [tag, id] of html.matchAll(/<[^>]+ id="([^"]+)"[^>]*>/g)) {
  elements[id] = { ...element(), checked: tag.includes(" checked") };
}
// A select discards unknown values. A plain string mock hides the damn bug.
for (const [, id, body] of html.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
  const select = elements[id];
  select.options = [...body.matchAll(/<option value="([^"]*)"[^>]*>/g)]
    .map(([tag, value]) => ({ value, selected: tag.includes(" selected") }));
  let current = (select.options.find(o => o.selected) || select.options[0]).value;
  Object.defineProperties(select, {
    value: { get: () => current, set(v) { current = this.options.some(o => o.value === v) ? v : ""; } },
    innerHTML: { set() { current = ""; this.options = []; } },
  });
}
const logsTab = { ...element(), value: "logs" };
elements["view-logs"].classList = { add() {} };
const document = {
  documentElement: element(), createElement: element,
  querySelector: selector => elements[selector.slice(1)],
  querySelectorAll: selector => selector === ".rowchk" ? rows :
    selector === 'input[name="view"]' ? [logsTab] : [],
};
const context = vm.createContext({
  document, setInterval() {},
  async fetch(path, opts) {
    if (opts.method === "POST") sent.push([path, JSON.parse(opts.body)]);
    const data = await replies[path];
    if (data instanceof Error) throw data;
    return { ok: true, json: async () => data || {} };
  },
});
const run = expr => vm.runInContext(expr, context);
let resolveEnums;
replies["/api/enums"] = new Promise(resolve => { resolveEnums = resolve; });
run(source("i18n.js"));
run(source("app.js"));
const tick = () => new Promise(resolve => setImmediate(resolve));
const { statusMsg, fBase, fFormat, fDownloadAll, btnStart } = elements;

async function presets() {
  fBase.value = "All";
  resolveEnums({ BaseModel: ["Anima", "Pony"] });
  await tick();
  assert.equal(fBase.value, "All");
  elements.fPresetName.value = "saved";
  const path = "/api/filter-presets?name=saved";
  replies[path] = { baseModel: "SDXL", format: "GGUF" };
  await elements.btnPresetLoad.click();
  await context.loadBaseModels();
  await elements.btnPopulate.click();
  const [route, body] = sent.pop();
  assert.equal(route, "/api/populate");
  assert.equal(body.baseModel, "SDXL");
  assert.equal(body.format, "GGUF");
  assert.deepEqual(fFormat.options.map(o => o.value), ["All", "SafeTensor", "GGUF"]);
  for (const key of ["type", "sort", "category", "checkpointType", "maxNsfwLevel"]) {
    replies[path] = { baseModel: "All", [key]: "Bogus" };
    await elements.btnPresetLoad.click();
    assert.match(statusMsg.textContent, /unsupported/i);
    assert.equal(fBase.value, "SDXL");
  }
  for (const format of ["ONNX", "Bogus"]) {
    replies[path] = { baseModel: "All", format };
    await elements.btnPresetLoad.click();
    assert.match(statusMsg.textContent, /unsupported/i);
    assert.equal(fBase.value, "SDXL");
    assert.equal(fFormat.value, "GGUF");
  }
}

async function picks() {
  replies["/api/run"] = { ok: true, pid: 123 };
  const mode = { value: "pick", type: "radio", classList: { contains: () => false } };
  const select = { options: [{ value: "5" }, { value: "9" }],
    get selectedOptions() { return this.options.filter(o => o.selected); } };
  const cell = { dataset: { id: "7" }, querySelector: s => s === "select.ver" ? select : mode };
  elements['ver-cell[data-id="7"]'] = cell;
  mode.closest = () => cell;
  rows.push({ checked: true, dataset: cell.dataset }, { checked: false, dataset: { id: "8" } });
  elements.modelBody.change({ target: mode });
  assert.equal(fDownloadAll.checked, false);
  assert.equal(select.options[0].selected, true);
  for (const values of [[], ["x"], ["5", "bad"], ["0"], ["1.2"], ["1e2"], ["9007199254740993"]]) {
    select.options = values.map(value => ({ value, selected: true }));
    await btnStart.click();
    assert.equal(sent.length, 0, `sent ${JSON.stringify(sent)}`);
    assert.match(statusMsg.textContent, /pick|version/i);
  }
  select.options = ["5", "9"].map(value => ({ value, selected: true }));
  elements.fLanguage.value = "ja";
  elements.fLanguage.change();
  for (const [choice, all, ids] of [["pick", false, [5, 9]], ["latest", false, ["latest"]], ["pick", true, []]]) {
    mode.value = choice;
    fDownloadAll.checked = all;
    await btnStart.click();
    const [path, body] = sent.pop();
    assert.equal(path, "/api/run");
    assert.equal(body.downloadAll, all);
    assert.deepEqual(body.selection, all ? [] : [{ modelId: 7, versionIds: ids }]);
    await context.pollStatus();
  }
  elements.fLanguage.value = "en";
  elements.fLanguage.change();
}

async function rendering() {
  const bad = '"><img src=x>';
  const model = { id: 7, versions: [{ id: 5, name: bad, sizeKB: bad }] };
  const preview = async items => {
    elements.modelBody.options = [];
    replies["/api/populate"] = { items };
    await elements.btnPopulate.click();
    sent.pop();
    return elements.modelBody.options;
  };
  assert.doesNotMatch(context.versionCellHtml({ id: bad, versions: [{ id: bad }] }), /<img/);
  const [row] = await preview([model]);
  assert.doesNotMatch(row.innerHTML, /<img|NaN|Infinity/);
  for (const size of ["abc", "1e500", -1, 9007199254740992, true]) {
    assert.equal(context.fmtSize(size), "—");
  }
  assert.equal(context.fmtSize(1024), "1.0 MiB");
  for (const id of [bad, 9007199254740992, "1e2", 0, true]) {
    for (const item of [{ ...model, id }, { id: 8, versions: [{ id }] }]) {
      assert.equal((await preview([model, item])).length, 0);
      assert.match(statusMsg.textContent, /failed/i);
    }
  }
}

async function options() {
  elements.fType.value = "Checkpoint";
  replies["/api/failures"] = { all: [], retryable: [] };
  logsTab.change();
  elements.fUpdateOnly.checked = true;
  elements.fRefreshSidecars.checked = true;
  assert.ok(elements.fLibraryCleanup?.checked);
  assert.equal(elements.fKeepOldVersions?.checked, false);
  elements.fLibraryCleanup.checked = false;
  elements.fKeepOldVersions.checked = true;
  for (const [button, route] of [["btnStart", "run"], ["btnHeal", "heal"], ["btnRetry", "retry-failed"]]) {
    replies[`/api/${route}`] = { ok: true, pid: 123 };
    await elements[button].click();
    const [path, body] = sent.pop();
    assert.equal(path, `/api/${route}`);
    assert.equal(body.writeSwarm, false);
    assert.equal(body.libraryCleanup, false);
    assert.equal(body.keepOldVersions, true);
    assert.equal(body.allowDeletions, undefined);
    if (route !== "retry-failed") assert.equal(body.type, "Checkpoint");
    if (route === "heal") assert.equal(body.refreshSidecars, true);
    if (route === "run") assert.equal(body.updateOnly, true);
    await context.pollStatus();
  }
}

async function categorize() {
  const stale = { phase: "done", counts: { ok: 45 }, current: { modelName: "old" } };
  const cat = { pid: 23, apply: false };
  replies["/api/categorize"] = { ok: true, ...cat, exitCode: 0 };
  await elements.btnCategorizeDry.click();
  assert.match(statusMsg.textContent, /completed.*exit 0/i);
  assert.equal(btnStart.disabled, false);
  assert.deepEqual(sent.pop(), ["/api/categorize", { apply: false, type: "Checkpoint" }]);
  replies["/api/categorize"] = { ok: true, pid: 23 };
  await elements.btnCategorizeApply.click();
  assert.deepEqual(sent.pop(), ["/api/categorize", { apply: true, type: "Checkpoint" }]);
  assert.doesNotMatch(statusMsg.textContent, /completed|done|success/i);
  for (const [exitCode, phase] of [[null, "RUNNING"], [3, "ERROR"], [0, "DONE"]]) {
    replies["/api/status"] = { job: stale, uiRunAlive: exitCode == null, categorize: { ...cat, apply: true, exitCode } };
    await context.pollStatus();
    assert.equal(elements.runPhase.textContent, `Status: ${phase}`);
    assert.equal(elements.runCurrent.textContent, "");
    assert.equal(elements.runCounts.textContent, "");
    assert.match(elements.logJob.textContent, /Categorize apply/);
    if (exitCode != null) assert.ok(elements.logJob.textContent.includes(`exit ${exitCode}`));
    if (exitCode === 3) assert.match(statusMsg.textContent, /failed.*exit 3/i);
    assert.equal(btnStart.disabled, exitCode == null);
  }
}

async function logs() {
  for (const error of [new Error("offline"), { error: "denied" }, {}]) {
    replies["/api/failures"] = error;
    await elements.btnRefreshFails.click();
    assert.doesNotMatch(statusMsg.textContent, /refreshed/i);
    assert.match(statusMsg.textContent, /offline|denied|invalid/i);
  }
  replies["/api/failures"] = { all: [], retryable: [] };
  await elements.btnRefreshFails.click();
  assert.match(statusMsg.textContent, /refreshed/i);
  replies["/api/events?after=0"] = { lines: [{ event: "old" }], next: 1 };
  replies["/api/events?after=1"] = { lines: [{ event: "new" }], next: 2 };
  await context.pollEvents();
  assert.match(elements.logBox.textContent, /old/);
  elements.btnClearLog.click();
  await context.pollEvents();
  assert.doesNotMatch(elements.logBox.textContent, /old/);
  assert.match(elements.logBox.textContent, /new/);
}

const launches = [["btnStart", "run"], ["btnHeal", "heal"], ["btnRetryResume", "retry-failed"],
  ["btnCategorizeDry", "categorize"]];

async function exits() {
  replies["/api/status"] = {};
  for (const [button, route] of launches) {
    for (const [exitCode, message] of [[null, /started/i], [3, /failed/i], [0, /completed.*exit 0/i]]) {
      replies[`/api/${route}`] = { ok: exitCode !== 3, pid: 77, exitCode };
      await elements[button].click();
      assert.equal(sent.pop()[0], `/api/${route}`);
      assert.match(statusMsg.textContent, message);
      assert.equal(btnStart.disabled, exitCode == null);
      await context.pollStatus();
    }
  }
}

function defer(path) {
  let release;
  replies[path] = new Promise(resolve => { release = resolve; });
  return release;
}

async function statusRaces() {
  const status = "/api/status";
  for (const [button, route] of launches) {
    const release = defer(status);
    const stale = context.pollStatus();
    replies[`/api/${route}`] = { ok: true, pid: 23 };
    await elements[button].click();
    assert.equal(sent.pop()[0], `/api/${route}`);
    assert.equal(btnStart.disabled, true);
    release({ job: { phase: "done" }, uiRunAlive: false });
    await stale;
    assert.equal(btnStart.disabled, true, route);
    if (route === "categorize") assert.equal(elements.runPhase.textContent, "Status: RUNNING");
    replies[status] = {};
    await context.pollStatus();
  }
  await elements.btnCategorizeDry.click();
  const release = defer(status);
  const older = context.pollStatus();
  const cat = { pid: 23, apply: false };
  replies[status] = { categorize: { ...cat, exitCode: 3 } };
  await context.pollStatus();
  release({ categorize: { ...cat, exitCode: null } });
  await older;
  assert.equal(elements.runPhase.textContent, "Status: ERROR");
  assert.equal(btnStart.disabled, false);
  assert.match(statusMsg.textContent, /failed.*exit 3/i);
  replies[status] = { job: { phase: "running", current: { modelName: "CLI" } } };
  await context.pollStatus();
  assert.equal(elements.runCurrent.textContent, "CLI");
  assert.equal(elements.runPhase.textContent, "Status: RUNNING");
}

async function maintenance() {
  const { fType, maintenanceType } = elements;
  for (const [button, route] of [["btnHeal", "heal"], ["btnCategorizeApply", "categorize"],
                                 ["btnCategorizeDry", "categorize"]]) {
    fType.value = "LORA";
    const release = defer("/api/filter-presets?name=saved");
    const pending = elements.btnPresetLoad.click();
    logsTab.change();
    assert.equal(maintenanceType.textContent, "LORA");
    release({ type: "All" });
    await pending;
    assert.equal(maintenanceType.textContent, "All");
    replies[`/api/${route}`] = { ok: true, pid: 44, exitCode: 0 };
    await elements[button].click();
    const [path, body] = sent.pop();
    assert.equal(path, `/api/${route}`);
    assert.equal(body.type, "All");
    maintenanceType.textContent = "LORA";
    const count = sent.length;
    await elements[button].click();
    assert.equal(sent.length, count);
    assert.equal(maintenanceType.textContent, "All");
    assert.match(statusMsg.textContent, /target.*changed/i);
  }
}

async function main() {
  await presets();
  await picks();
  await rendering();
  await options();
  await categorize();
  await logs();
  await exits();
  await statusRaces();
  await maintenance();
}
main().catch(err => { console.error(err); process.exitCode = 1; });
