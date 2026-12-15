"use strict";
const $ = id => document.getElementById(id);
const workFields = [
  ["cpu","CPU"], ["os","Operating system"], ["runtime","Runner and version"],
  ["model_revision","Model revision"], ["artifact_sha256","Artifact SHA-256"],
  ["threads","Threads",1], ["prompt_tokens","Prompt tokens",0],
  ["output_tokens","Output tokens",1], ["context_tokens","Context tokens",1],
  ["batch_tokens","Batch tokens",1], ["workload_id","Workload ID"],
  ["state","Runtime state",["cold","warm"]],
  ["cache_dtype","KV cache data type",["f16","bf16","f32"]],
];
const budgetFields = [
  ["ram_mib","RAM allowance (MiB)",1], ["reserve_mib","System reserve (MiB)",0],
  ["max_ttft_ms","Maximum first-token latency (ms)",1],
];
const reasons = {
  exact_measured_profile: "The matching measured workload stayed within the supplied RAM and latency limits.",
  no_exact_profile: "No exact measurements match all the hardware and workload settings. No fit prediction was made.",
  synthetic_profile: "Only synthetic measurements match. No fit prediction was made.",
  failed_measured_runs: "Some measured runs failed. A fit cannot be verified.",
  insufficient_measured_runs: "Fewer than 20 matching measured runs are available.",
  context_above_model_limit: "Requested context exceeds the model's configured context limit.",
  prompt_and_output_above_context: "Prompt plus output tokens exceed the requested context.",
  observed_peak_rss_above_ram_budget: "Observed peak resident memory exceeds the RAM budget after reserve.",
  observed_p95_ttft_above_latency_budget: "Observed p95 time to first token exceeds the latency budget.",
};
const decisions = {
  within_observed_budget: "Within the observed budget",
  over_budget: "Over budget",
  not_verified: "Not verified",
};
let original = null;
let report = null;
const mib = n => n === null ? "Not measured" : `${(n / 1048576).toFixed(2)} MiB`;
function setError(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function hideResult() {
  report = null;
  $("result").hidden = true;
}
function createFields(group, defs) {
  for (const [key, caption, type] of defs) {
    const label = document.createElement("label");
    const field = document.createElement(Array.isArray(type) ? "select" : "input");
    field.id = `${group}-${key}`;
    label.textContent = caption;
    label.htmlFor = field.id;
    field.required = true;
    if (Array.isArray(type)) {
      for (const value of type) {
        const option = document.createElement("option");
        option.textContent = option.value = value;
        field.append(option);
      }
    } else if (typeof type === "number") {
      field.type = "number";
      field.min = type;
      field.step = 1;
    } else {
      field.maxLength = key === "artifact_sha256" ? 64 : 200;
      if (key === "artifact_sha256") field.pattern = "[0-9a-f]{64}";
    }
    label.append(field);
    $(group).append(label);
  }
}
function setFields(bundle) {
  for (const [group, defs] of [["workload",workFields],["budget",budgetFields]]) {
    for (const [key] of defs) $(`${group}-${key}`).value = bundle[group][key];
  }
}
function readFields(group, defs) {
  return Object.fromEntries(defs.map(([key, , type]) => {
    const field = $(`${group}-${key}`);
    if (!field.checkValidity()) {
      if (group === "workload") field.closest("details").open = true;
      field.reportValidity();
      throw new Error("Check the highlighted setting.");
    }
    return [key, typeof type === "number" ? field.valueAsNumber : field.value];
  }));
}
async function evaluate(raw) {
  const response = await fetch("/api/evaluate", {method:"POST",headers:{"Content-Type":"application/json"},body:raw});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "Unable to evaluate this request.");
  return value;
}
function metric(label, value) {
  const block = document.createElement("div");
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = label;
  dd.textContent = value;
  block.append(dt, dd);
  $("metrics").append(block);
}
function render(result) {
  report = result;
  $("result").hidden = false;
  $("result-heading").textContent = decisions[result.decision];
  $("reason").textContent = result.reasons.map(reason => reasons[reason] || reason).join(" ");
  $("metrics").replaceChildren();
  metric("RAM after system reserve", mib(result.available_ram_bytes));
  metric("Estimated dense KV cache", mib(result.dense_kv_bytes_estimate));
  metric("First-token budget", `${result.max_ttft_ms} ms`);
  const p = result.profile;
  if (p) {
    metric("Max observed peak RSS", mib(p.max_observed_peak_rss_bytes));
    metric("Observed p95 first-token latency", p.observed_nearest_rank_p95_ttft_ms === null ? "Not measured" : `${p.observed_nearest_rank_p95_ttft_ms} ms`);
    metric("Successful / failed runs", `${p.successful_runs} / ${p.failed_runs}`);
    if (p.failure_types.length) metric("Runtime failures", p.failure_types.join(", "));
  }
  $("provenance").textContent = p
    ? `Profile source (${p.provenance}): ${p.source}. Model metadata: ${result.model_config_source}`
    : `No matching profile shown. Model metadata: ${result.model_config_source}`;
}
async function load(getRaw, name) {
  if ($("bundle").disabled) return;
  const controls = [$("bundle"), ...document.querySelectorAll("button")];
  for (const control of controls) control.disabled = true;
  original = null;
  setError();
  hideResult();
  $("planner").hidden = true;
  $("source").textContent = "Validating bundle…";
  try {
    const raw = await getRaw();
    const result = await evaluate(raw);
    original = JSON.parse(raw);
    setFields(original);
    $("source").textContent = `${name} · ${original.profiles.length} profile(s) · ${original.workload.cpu}, ${original.workload.os}`;
    $("planner").hidden = false;
    render(result);
  } catch (error) {
    $("source").textContent = "No valid bundle loaded.";
    setError(error.message);
  } finally {
    for (const control of controls) control.disabled = false;
    $("bundle").value = "";
  }
}
createFields("workload",workFields);
createFields("budget",budgetFields);
$("planner").noValidate = true;
$("bundle").addEventListener("change", event => {
  const file = event.target.files[0];
  if (!file) return;
  load(async () => {
    if (file.size > 1000000) throw new Error("Choose a JSON file up to 1,000,000 bytes.");
    return new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
  }, file.name);
});
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => load(async () => {
    const response = await fetch(`/examples/${button.dataset.example}`);
    if (!response.ok) throw new Error("Unable to load the bundled example.");
    return response.text();
  }, button.textContent));
}
$("planner").addEventListener("input", () => { hideResult(); setError(); });
$("planner").addEventListener("submit", async event => {
  event.preventDefault();
  if (!original || $("bundle").disabled) return;
  setError();
  hideResult();
  const controls = [$("bundle"), ...document.querySelectorAll("button"), ...$("planner").querySelectorAll("input, select")];
  try {
    const workload = readFields("workload", workFields);
    const budget = readFields("budget", budgetFields);
    for (const control of controls) control.disabled = true;
    render(await evaluate(JSON.stringify({...original, workload, budget})));
  } catch (error) {
    setError(error.message);
  } finally {
    for (const control of controls) control.disabled = false;
  }
});
$("download").addEventListener("click", () => {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report,null,2) + "\n"],{type:"application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "llm-budget-report.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
});
