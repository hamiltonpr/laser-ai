---
name: insights
description: >-
  Use when the user asks about patterns, insights, or behavioral analysis — e.g.
  "what patterns do you see", "insights", "how am I doing", "behavioral analysis".
  Analyzes Cursor agent chat transcripts (not Claude Code sessions).
disable-model-invocation: true
---

# Behavioral Insights (Cursor)

Adapted from the [claude-view `/insights` skill](https://github.com/tombelieber/claude-view/blob/main/packages/plugin/skills/insights/SKILL.md), but reads **Cursor agent transcripts** instead of Claude Code + MCP.

**Data source:** `~/.cursor/projects/*/agent-transcripts/**/*.jsonl`  
**Analyzer:** `.cursor/skills/insights/scripts/analyze_cursor_chats.py`

## When to use

Invoke via `/insights` or when the user asks:
- "what patterns do you see"
- "how am I doing"
- "behavioral analysis"
- "insights on my Cursor usage"

## Steps

### 1. Run the analyzer

From the repo root (or anywhere):

```bash
python3 .cursor/skills/insights/scripts/analyze_cursor_chats.py --pretty
```

Useful filters:

```bash
# This Jetson workspace only
python3 .cursor/skills/insights/scripts/analyze_cursor_chats.py --project mnt-ssd --pretty

# Last 30 days
python3 .cursor/skills/insights/scripts/analyze_cursor_chats.py --days 30 --pretty

# Include subagent transcripts
python3 .cursor/skills/insights/scripts/analyze_cursor_chats.py --include-subagents --pretty
```

Parse the JSON output. Do **not** guess — use the script results.

### 2. Read sample transcripts for qualitative depth

After the aggregate stats, spot-check 2–3 recent parent sessions (not subagents unless asked):

- Find recent dirs: `~/.cursor/projects/<slug>/agent-transcripts/<uuid>/<uuid>.jsonl`
- Read user turns: look for vague prompts, repeated corrections, abandoned threads, or strong workflows
- Note friction: "no", "still broken", "try again", re-explaining context

Prefer **parent** session transcripts over `subagents/` unless the user asks about background agents.

### 3. Present findings

Use this structure (same shape as claude-view insights):

```markdown
## Behavioral Insights

*Cursor chats · [session count] sessions · [project filter or "all projects"]*

### Patterns
- [insight] — [frequency/impact]
(group by: Tool usage, Focus areas, Prompting, Friction, Hot files, Delegation)

### Trends
- [metric]: [direction] ([before] → [after])

### Benchmarks
- Sessions analyzed: N
- Avg tool calls / session: X
- Avg user turns / session: Y
- Avg prompt length (words): Z
- Correction rate: W%

### Recent sessions
| When | Project | Preview |
|------|---------|---------|
| … | … | first user query truncated |

### Recommendations
- [actionable suggestion grounded in the data]
- [non-obvious workflow tip — e.g. shorter prompts, `.cursor/rules`, skills, fresh chat when context bloats]
```

Keep recommendations **specific** — cite a pattern from the JSON or a transcript you read, not generic AI advice.

### 4. If no data

If `session_count` is 0:

- Confirm Cursor agent chats exist under `~/.cursor/projects/`
- Try dropping `--project` / `--days` filters
- Note that only **agent** transcripts are indexed (not every UI chat mode may persist the same way)

## Optional: update CLAUDE.md

Only when the user explicitly asks to merge insights into project docs — not on every `/insights` run.

## Constraints

- Read-only — do not modify transcripts
- Never surface secrets from `.git-credentials`, env files, or dashboard prefs
- Do not call claude-view MCP tools; this skill is Cursor-native
- Subagent transcripts are optional — default to parent sessions for "how the user works" analysis
