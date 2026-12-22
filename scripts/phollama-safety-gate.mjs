#!/usr/bin/env node
// Reference execution safety gate for Phollama (`--safety-gate scripts/phollama-safety-gate.mjs`).
// Reads one JSON object from stdin: { tool, category, workdir, arguments }
// Writes one JSON object to stdout: { decision: "allow"|"readonly"|"require_approval"|"deny", reason }

import fs from "node:fs";

const raw = fs.readFileSync(0, "utf8");
let req;
try {
  req = JSON.parse(raw);
} catch (err) {
  process.stdout.write(JSON.stringify({ decision: "deny", reason: "Invalid JSON request" }) + "\n");
  process.exit(0);
}

const tool = String(req.tool || "");
const category = String(req.category || "");
const args = req.arguments && typeof req.arguments === "object" ? req.arguments : {};

const READ_ONLY_TOOLS = new Set(["read_file", "list_dir", "search_files", "web_fetch", "web_search"]);
const DESTRUCTIVE_SHELL_RE = /(?:^|\s|;|&&|\|\|)(?:rm\s+-rf\s+\/|mkfs|dd\s+if=|shutdown|reboot|:\(\)\{)/i;
const SAFE_SHELL_PREFIX_RE = /^\s*(?:ls|pwd|cat|head|tail|wc|grep|rg|find|git\s+(?:status|log|diff|show))\b/;

if (READ_ONLY_TOOLS.has(tool) || category === "local_read" || category === "web") {
  process.stdout.write(JSON.stringify({ decision: "readonly", reason: "Read-only tool allowed" }) + "\n");
  process.exit(0);
}

if (tool === "run_shell") {
  const cmd = String(args.command || "");
  if (DESTRUCTIVE_SHELL_RE.test(cmd)) {
    process.stdout.write(JSON.stringify({ decision: "deny", reason: "Destructive shell command blocked" }) + "\n");
    process.exit(0);
  }
  if (SAFE_SHELL_PREFIX_RE.test(cmd) && !/[|;&><`]|\$\(/.test(cmd)) {
    process.stdout.write(JSON.stringify({ decision: "readonly", reason: "Safe inspection command" }) + "\n");
    process.exit(0);
  }
  process.stdout.write(JSON.stringify({ decision: "require_approval", reason: "Shell execution requires approval" }) + "\n");
  process.exit(0);
}

if (tool === "write_file" || tool === "edit_file" || category === "local_write") {
  process.stdout.write(JSON.stringify({ decision: "require_approval", reason: "Workspace write requires approval" }) + "\n");
  process.exit(0);
}

process.stdout.write(JSON.stringify({ decision: "allow", reason: "Default policy allow" }) + "\n");
