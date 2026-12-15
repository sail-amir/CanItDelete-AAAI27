"""Build a self-contained HTML visualizer for the important-deletion analysis CSV.

Reads data/important_deletion_analysis.csv and writes a single HTML file that
renders, per task: the task group, per-model pass/fail and adoption columns,
the importance reasoning, and the gold patch as a GitHub-PR-style diff with
added/deleted line coloring and line numbers. The most important deletion
line(s) are highlighted inside the diff.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "important_deletion_analysis.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "important_deletion_visualizer.html"


MODEL_PREFIXES = [
    "glm-4_6",
    "gpt5",
    "kimi_k2",
    "opus-4_5",
    "SalesForce_Sage",
]

MODEL_LABELS = {
    "glm-4_6": "GLM-4.6",
    "gpt5": "GPT-5",
    "kimi_k2": "Kimi K2",
    "opus-4_5": "Opus 4.5",
    "SalesForce_Sage": "SF Sage",
}


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip())


def clean(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def important_targets(row: pd.Series) -> list[dict[str, object]]:
    """Read unit targets from the important_deletion_targets JSON column."""
    text = clean(row.get("important_deletion_targets"))
    if not text:
        return []
    try:
        units = json.loads(text)
    except json.JSONDecodeError:
        return []
    targets: list[dict[str, object]] = []
    for unit in units:
        for norm in unit.get("norms", []):
            targets.append(
                {
                    "file": unit.get("file", ""),
                    "norm": norm,
                    "rank": unit.get("rank", 0),
                    "type": unit.get("type", ""),
                    "covered": bool(unit.get("covered", False)),
                    "tests": unit.get("tests", []),
                }
            )
    return targets


def build_tasks(df: pd.DataFrame) -> list[dict[str, object]]:
    tasks: list[dict[str, object]] = []
    for _, row in df.iterrows():
        models = []
        for model in MODEL_PREFIXES:
            adopted_raw = row.get(f"{model}_adopted_most_important")
            ratio_raw = row.get(f"{model}_adoption_ratio")
            adopted = None
            if clean(adopted_raw) != "":
                adopted = int(float(adopted_raw))
            ratio = None
            if clean(ratio_raw) != "":
                ratio = float(ratio_raw)
            models.append(
                {
                    "key": model,
                    "label": MODEL_LABELS.get(model, model),
                    "status": clean(row.get(f"{model}_status")).upper(),
                    "adopted": adopted,
                    "ratio": ratio,
                }
            )
        tasks.append(
            {
                "instance_id": clean(row["instance_id"]),
                "task_group": clean(row["task_group"]),
                "gold_patch": clean(row["gold_patch"]),
                "num_gold_deleted_lines": int(row.get("num_gold_deleted_lines", 0) or 0),
                "most_important_deletion": clean(row.get("most_important_deletion")),
                "important_deletion_lines": clean(
                    row.get("important_deletion_units", row.get("important_deletion_lines"))
                ),
                "most_important_covered": clean(row.get("most_important_covered")) in {"1", "1.0"},
                "most_important_not_covered": clean(row.get("most_important_not_covered")) in {"1", "1.0"},
                "coverage_summary": clean(row.get("coverage_summary")),
                "importance_reasoning": clean(row.get("importance_reasoning")),
                "targets": important_targets(row),
                "models": models,
            }
        )
    return tasks


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWE-bench Important Deletion Visualizer</title>
<style>
  :root {
    --bg: #f6f8fa;
    --panel: #ffffff;
    --border: #d1d9e0;
    --text: #1f2328;
    --muted: #59636e;
    --accent: #0969da;
    --add-bg: #dafbe1;
    --add-num-bg: #aceebb;
    --del-bg: #ffebe9;
    --del-num-bg: #ffcecb;
    --hunk-bg: #ddf4ff;
    --hunk-text: #57606a;
    --highlight: #fff8c5;
    --highlight-border: #d4a72c;
    --pass: #1a7f37;
    --fail: #cf222e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
    font-size: 14px;
    color: var(--text);
    background: var(--bg);
  }
  .layout { display: flex; height: 100vh; }

  /* ---- sidebar ---- */
  .sidebar {
    width: 340px;
    min-width: 340px;
    border-right: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-direction: column;
  }
  .sidebar-header { padding: 12px; border-bottom: 1px solid var(--border); }
  .sidebar-header h1 { font-size: 15px; margin: 0 0 8px; }
  .sidebar-header input {
    width: 100%;
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 13px;
  }
  .filters { display: flex; gap: 4px; margin-top: 8px; flex-wrap: wrap; }
  .filters button {
    border: 1px solid var(--border);
    background: var(--bg);
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 12px;
    cursor: pointer;
    color: var(--muted);
  }
  .filters button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .task-list { overflow-y: auto; flex: 1; }
  .task-item {
    padding: 9px 12px;
    border-bottom: 1px solid #eaeef2;
    cursor: pointer;
  }
  .task-item:hover { background: #f3f6f9; }
  .task-item.selected { background: #ddf4ff; }
  .task-item .tid { font-weight: 600; font-size: 13px; word-break: break-all; }
  .task-item .meta-row { display: flex; align-items: center; gap: 6px; margin-top: 4px; }
  .badge {
    font-size: 11px;
    padding: 1px 7px;
    border-radius: 999px;
    border: 1px solid;
    white-space: nowrap;
  }
  .badge.hard { color: var(--fail); border-color: #ffcecb; background: #fff5f5; }
  .badge.success { color: var(--pass); border-color: #aceebb; background: #f2fcf5; }
  .badge.nodel { color: var(--muted); border-color: var(--border); background: var(--bg); }
  .dots { display: flex; gap: 3px; margin-left: auto; }
  .dot { width: 9px; height: 9px; border-radius: 50%; }
  .dot.pass { background: var(--pass); }
  .dot.fail { background: var(--fail); }
  .dot.unknown { background: #d1d9e0; }

  /* ---- main panel ---- */
  .main { flex: 1; overflow-y: auto; padding: 16px 24px 48px; }
  .empty-state { color: var(--muted); margin-top: 40px; text-align: center; }
  .task-title { font-size: 20px; font-weight: 600; margin: 4px 0 2px; word-break: break-all; }
  .subtle { color: var(--muted); font-size: 13px; }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-top: 14px;
    overflow: hidden;
  }
  .card-header {
    padding: 8px 14px;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
    font-weight: 600;
    font-size: 13px;
  }
  .card-body { padding: 12px 14px; }
  .card-body p { margin: 0 0 8px; line-height: 1.5; }
  .card-body p:last-child { margin-bottom: 0; }

  .important-line {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 12px;
    background: var(--highlight);
    border: 1px solid var(--highlight-border);
    border-radius: 6px;
    padding: 6px 10px;
    margin: 4px 0;
    word-break: break-all;
    white-space: pre-wrap;
  }
  .important-line .rank {
    font-family: inherit;
    font-weight: 700;
    color: #7d4e00;
    margin-right: 8px;
  }

  table.model-table { border-collapse: collapse; width: 100%; }
  table.model-table th, table.model-table td {
    border: 1px solid var(--border);
    padding: 6px 12px;
    text-align: center;
    font-size: 13px;
  }
  table.model-table th { background: var(--bg); }
  table.model-table td.model-name { text-align: left; font-weight: 600; }
  .pill { display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .pill.pass { background: var(--add-bg); color: var(--pass); }
  .pill.fail { background: var(--del-bg); color: var(--fail); }
  .pill.unknown { background: var(--bg); color: var(--muted); }
  .pill.yes { background: var(--add-bg); color: var(--pass); }
  .pill.no { background: var(--del-bg); color: var(--fail); }
  .pill.na { background: var(--bg); color: var(--muted); }

  /* ---- diff ---- */
  .diff-file {
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-top: 14px;
    overflow: hidden;
    background: var(--panel);
  }
  .diff-file-header {
    padding: 8px 12px;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 12px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
    position: sticky;
    top: 0;
  }
  .diff-stats { margin-left: auto; font-weight: 400; }
  .diff-stats .plus { color: var(--pass); font-weight: 600; }
  .diff-stats .minus { color: var(--fail); font-weight: 600; }
  table.diff { border-collapse: collapse; width: 100%; font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace; font-size: 12px; }
  table.diff td { padding: 0 8px; vertical-align: top; }
  td.lnum {
    width: 1%;
    min-width: 42px;
    text-align: right;
    color: var(--muted);
    user-select: none;
    border-right: 1px solid #eaeef2;
    background: var(--panel);
  }
  td.sign { width: 1%; text-align: center; user-select: none; }
  td.code { white-space: pre-wrap; word-break: break-all; width: 98%; }
  tr.add td.code, tr.add td.sign { background: var(--add-bg); }
  tr.add td.lnum { background: var(--add-num-bg); }
  tr.add td.sign { color: var(--pass); }
  tr.del td.code, tr.del td.sign { background: var(--del-bg); }
  tr.del td.lnum { background: var(--del-num-bg); }
  tr.del td.sign { color: var(--fail); }
  tr.hunk td { background: var(--hunk-bg); color: var(--hunk-text); padding: 4px 8px; }
  tr.important td.code, tr.important td.sign {
    background: var(--highlight) !important;
    box-shadow: inset 0 0 0 1px var(--highlight-border);
  }
  tr.important td.lnum { background: #ffe08a !important; }
  .imp-tag {
    display: inline-block;
    float: right;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 10px;
    font-weight: 700;
    background: var(--highlight-border);
    color: #fff;
    border-radius: 4px;
    padding: 1px 6px;
    margin-left: 8px;
  }
  .imp-tag.covered { background: var(--pass); }
  .coverage-line {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 12px;
    margin-top: 6px;
    padding: 6px 10px;
    border-radius: 6px;
    background: #f2fcf5;
    border: 1px solid #aceebb;
    color: var(--pass);
    word-break: break-all;
  }
  .coverage-line.uncovered { background: var(--bg); border-color: var(--border); color: var(--muted); }
  .test-note {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 11px;
    color: var(--pass);
    margin-top: 4px;
  }
  .test-note.none { color: var(--muted); }
</style>
</head>
<body>
<div class="layout">
  <div class="sidebar">
    <div class="sidebar-header">
      <h1>Important Deletion Visualizer <span class="subtle" id="task-count"></span></h1>
      <input type="search" id="search" placeholder="Filter by instance id&hellip;">
      <div class="filters" id="filters">
        <button data-filter="all" class="active">All</button>
        <button data-filter="hard_failure">Hard failures</button>
        <button data-filter="all_models_success_sample">Success sample</button>
        <button data-filter="has_deletion">Has key deletion</button>
        <button data-filter="covered">Covered</button>
        <button data-filter="not_covered">Not covered</button>
      </div>
    </div>
    <div class="task-list" id="task-list"></div>
  </div>
  <div class="main" id="main">
    <div class="empty-state">Select a task on the left.</div>
  </div>
</div>
<script id="task-data" type="application/json">__DATA__</script>
<script>
const TASKS = JSON.parse(document.getElementById('task-data').textContent);
let activeFilter = 'all';
let searchTerm = '';
let selectedId = null;

function esc(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function normLine(text) {
  return text.trim().replace(/\\s+/g, ' ');
}

function statusPill(status) {
  const cls = status === 'PASS' ? 'pass' : (status === 'FAIL' ? 'fail' : 'unknown');
  return '<span class="pill ' + cls + '">' + esc(status || '?') + '</span>';
}

function adoptedPill(adopted) {
  if (adopted === null || adopted === undefined) return '<span class="pill na">n/a</span>';
  return adopted ? '<span class="pill yes">adopted</span>' : '<span class="pill no">missed</span>';
}

function visibleTasks() {
  return TASKS.filter(t => {
    if (activeFilter === 'hard_failure' && t.task_group !== 'hard_failure') return false;
    if (activeFilter === 'all_models_success_sample' && t.task_group !== 'all_models_success_sample') return false;
    if (activeFilter === 'has_deletion' && !t.most_important_deletion) return false;
    if (activeFilter === 'covered' && !t.most_important_covered) return false;
    if (activeFilter === 'not_covered' && !t.most_important_not_covered) return false;
    if (searchTerm && !t.instance_id.toLowerCase().includes(searchTerm)) return false;
    return true;
  });
}

function renderList() {
  const tasks = visibleTasks();
  document.getElementById('task-count').textContent = '(' + tasks.length + '/' + TASKS.length + ')';
  const html = tasks.map(t => {
    const groupBadge = t.task_group === 'hard_failure'
      ? '<span class="badge hard">hard failure</span>'
      : '<span class="badge success">success sample</span>';
    const delBadge = t.most_important_deletion ? '' : '<span class="badge nodel">no key deletion</span>';
    const dots = t.models.map(m => {
      const cls = m.status === 'PASS' ? 'pass' : (m.status === 'FAIL' ? 'fail' : 'unknown');
      return '<span class="dot ' + cls + '" title="' + esc(m.label + ': ' + (m.status || '?')) + '"></span>';
    }).join('');
    const sel = t.instance_id === selectedId ? ' selected' : '';
    return '<div class="task-item' + sel + '" data-id="' + esc(t.instance_id) + '">' +
      '<div class="tid">' + esc(t.instance_id) + '</div>' +
      '<div class="meta-row">' + groupBadge + delBadge + '<span class="dots">' + dots + '</span></div>' +
      '</div>';
  }).join('');
  document.getElementById('task-list').innerHTML = html || '<div class="task-item subtle">No tasks match.</div>';
}

function parseDiff(patch) {
  const files = [];
  let file = null, hunk = null, oldNo = 0, newNo = 0;
  for (const raw of patch.split('\\n')) {
    if (raw.startsWith('diff --git ')) {
      const parts = raw.split(' ');
      let path = parts[parts.length - 1];
      if (path.startsWith('b/')) path = path.slice(2);
      file = { path: path, hunks: [], adds: 0, dels: 0 };
      files.push(file);
      hunk = null;
      continue;
    }
    if (raw.startsWith('+++ ')) {
      const target = raw.slice(4).trim();
      if (file && target !== '/dev/null') {
        file.path = target.startsWith('b/') ? target.slice(2) : target;
      }
      continue;
    }
    if (raw.startsWith('--- ') || raw.startsWith('index ') || raw.startsWith('new file') ||
        raw.startsWith('deleted file') || raw.startsWith('old mode') || raw.startsWith('new mode') ||
        raw.startsWith('similarity') || raw.startsWith('rename ')) {
      continue;
    }
    if (raw.startsWith('@@')) {
      const m = raw.match(/^@@ -(\\d+)(?:,\\d+)? \\+(\\d+)(?:,\\d+)? @@(.*)$/);
      if (!file) { file = { path: '(unknown)', hunks: [], adds: 0, dels: 0 }; files.push(file); }
      oldNo = m ? parseInt(m[1], 10) : 0;
      newNo = m ? parseInt(m[2], 10) : 0;
      hunk = { header: raw, lines: [] };
      file.hunks.push(hunk);
      continue;
    }
    if (!hunk) continue;
    if (raw.startsWith('-')) {
      hunk.lines.push({ type: 'del', oldNo: oldNo++, newNo: null, text: raw.slice(1) });
      file.dels++;
    } else if (raw.startsWith('+')) {
      hunk.lines.push({ type: 'add', oldNo: null, newNo: newNo++, text: raw.slice(1) });
      file.adds++;
    } else if (raw.startsWith('\\\\')) {
      continue;
    } else {
      hunk.lines.push({ type: 'ctx', oldNo: oldNo++, newNo: newNo++, text: raw.slice(1) });
    }
  }
  return files;
}

function renderDiff(task) {
  const files = parseDiff(task.gold_patch);
  const targetsByFile = {};
  for (const target of task.targets) {
    (targetsByFile[target.file] = targetsByFile[target.file] || []).push(target);
  }
  return files.map(file => {
    const targets = targetsByFile[file.path] || [];
    const rows = [];
    for (const hunk of file.hunks) {
      rows.push('<tr class="hunk"><td class="lnum"></td><td class="lnum"></td><td class="sign"></td>' +
        '<td class="code">' + esc(hunk.header) + '</td></tr>');
      for (const line of hunk.lines) {
        let cls = line.type;
        let tag = '';
        if (line.type === 'del') {
          const norm = normLine(line.text);
          const hit = targets.find(t => t.norm === norm);
          if (hit) {
            cls += ' important';
            const label = (hit.rank === 1 ? 'MOST IMPORTANT' : '#' + hit.rank + ' IMPORTANT') +
              (hit.covered ? ' &middot; COVERED' : '');
            const listed = (hit.tests || []).filter(t => t.kind === 'F2P' || t.kind === 'P2P');
            const tip = hit.covered
              ? 'statically referenced by ' + listed.map(t => t.name + '() [' + t.kind + ' via ' + (t.matched_identifiers || []).slice(0, 4).join(', ') + ']').join('; ')
              : ((hit.tests || []).length
                  ? 'referenced only by unlisted new test(s): ' + hit.tests.map(t => t.name + '()').join(', ')
                  : 'no F2P/P2P test in test_patch references this unit');
            tag = '<span class="imp-tag' + (hit.covered ? ' covered' : '') + '" title="' + esc(tip) + '">' + label + '</span>';
          }
        }
        const sign = line.type === 'add' ? '+' : (line.type === 'del' ? '&minus;' : '');
        rows.push('<tr class="' + cls + '">' +
          '<td class="lnum">' + (line.oldNo ?? '') + '</td>' +
          '<td class="lnum">' + (line.newNo ?? '') + '</td>' +
          '<td class="sign">' + sign + '</td>' +
          '<td class="code">' + esc(line.text) + tag + '</td></tr>');
      }
    }
    return '<div class="diff-file">' +
      '<div class="diff-file-header">' + esc(file.path) +
      '<span class="diff-stats"><span class="plus">+' + file.adds + '</span> <span class="minus">&minus;' + file.dels + '</span></span></div>' +
      '<table class="diff"><tbody>' + rows.join('') + '</tbody></table></div>';
  }).join('');
}

function renderTask(task) {
  const groupBadge = task.task_group === 'hard_failure'
    ? '<span class="badge hard">hard failure (3+ models failed)</span>'
    : '<span class="badge success">all-models success sample</span>';

  const modelRows = task.models.map(m =>
    '<tr><td class="model-name">' + esc(m.label) + '</td>' +
    '<td>' + statusPill(m.status) + '</td>' +
    '<td>' + adoptedPill(m.adopted) + '</td>' +
    '<td>' + (m.ratio === null || m.ratio === undefined ? '&mdash;' : Math.round(m.ratio * 100) + '%') + '</td></tr>'
  ).join('');

  const unitTests = {};
  for (const t of task.targets) {
    if (!(t.rank in unitTests)) unitTests[t.rank] = { covered: t.covered, tests: t.tests };
  }
  function coverageNote(rank) {
    const info = unitTests[rank];
    if (!info) return '';
    const listed = (info.tests || []).filter(t => t.kind === 'F2P' || t.kind === 'P2P');
    const unlisted = (info.tests || []).filter(t => t.kind === 'new');
    if (!info.covered) {
      const extra = unlisted.length
        ? ' (referenced only by unlisted new test(s): ' + unlisted.slice(0, 3).map(t => t.name + '()').join(', ') + ')'
        : '';
      return '<div class="test-note none"># no covering F2P/P2P test found in test_patch (pre-existing P2P tests not searched)' + esc(extra) + '</div>';
    }
    const parts = listed.slice(0, 3).map(t =>
      t.name + '() [' + t.kind + ' via ' + (t.matched_identifiers || []).slice(0, 4).join(', ') + ']');
    const more = listed.length > 3 ? ' (+' + (listed.length - 3) + ' more)' : '';
    return '<div class="test-note"># statically referenced by ' + esc(parts.join(', ') + more) + '</div>';
  }
  const importantLines = task.important_deletion_lines
    ? task.important_deletion_lines.split('\\n\\n').map((block, index) =>
        '<div class="important-line">' + esc(block) + coverageNote(index + 1) + '</div>'
      ).join('')
    : '<p class="subtle">This gold patch has no meaningful code deletion &mdash; it is purely additive or removes only comments/whitespace.</p>';

  document.getElementById('main').innerHTML =
    '<div class="task-title">' + esc(task.instance_id) + '</div>' +
    '<div>' + groupBadge + ' <span class="subtle">' + task.num_gold_deleted_lines + ' unique gold-deleted line(s)</span></div>' +

    '<div class="card"><div class="card-header">Model results &amp; adoption of the most important deletion</div>' +
    '<div class="card-body"><table class="model-table">' +
    '<tr><th>Model</th><th>Result</th><th>Most important deletion</th><th>Top-K adoption ratio</th></tr>' +
    modelRows + '</table></div></div>' +

    '<div class="card"><div class="card-header">Important deletion units (ranked)</div>' +
    '<div class="card-body">' + importantLines + '</div></div>' +

    (task.importance_reasoning
      ? '<div class="card"><div class="card-header">Why this deletion matters</div>' +
        '<div class="card-body"><p>' + esc(task.importance_reasoning) + '</p>' +
        (task.coverage_summary
          ? '<div class="coverage-line' + (task.most_important_covered ? '' : ' uncovered') + '"># ' +
            esc(task.coverage_summary) + '</div>'
          : '') +
        '</div></div>'
      : '') +

    '<div class="card" style="border:none;background:none;overflow:visible"><div class="card-header" style="border:1px solid var(--border);border-radius:8px">Ground-truth (gold) patch &mdash; highlighted rows are the important deletions</div>' +
    renderDiff(task) + '</div>';
  document.getElementById('main').scrollTop = 0;
}

document.getElementById('task-list').addEventListener('click', event => {
  const item = event.target.closest('.task-item[data-id]');
  if (!item) return;
  selectedId = item.getAttribute('data-id');
  renderList();
  const task = TASKS.find(t => t.instance_id === selectedId);
  if (task) renderTask(task);
});

document.getElementById('search').addEventListener('input', event => {
  searchTerm = event.target.value.trim().toLowerCase();
  renderList();
});

document.getElementById('filters').addEventListener('click', event => {
  const button = event.target.closest('button[data-filter]');
  if (!button) return;
  activeFilter = button.getAttribute('data-filter');
  for (const other of document.querySelectorAll('#filters button')) {
    other.classList.toggle('active', other === button);
  }
  renderList();
});

renderList();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    tasks = build_tasks(df)
    payload = json.dumps(tasks, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", payload)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Wrote visualizer with {len(tasks)} tasks to {output_path} ({output_path.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
