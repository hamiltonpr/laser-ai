#!/usr/bin/env python3
"""Aggregate behavioral patterns from Cursor agent transcripts (jsonl)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CURSOR_ROOT = Path.home() / ".cursor" / "projects"
TS_RE = re.compile(r"<timestamp>([^<]+)</timestamp>", re.I)
USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.S | re.I)
PATH_RE = re.compile(r"(/[\w./-]+(?:\.py|\.md|\.json|\.html|\.tsx?|\.jsx?))")
CORRECTION_RE = re.compile(
    r"\b(no[, ]|actually|instead|rather|wrong|still|doesn't work|didn't work|not working|try again|stop)\b",
    re.I,
)
TOPIC_KEYWORDS = {
    "dashboard": r"\bdashboard\b",
    "laser": r"\blaser\b",
    "mlp": r"\bmlp\b|\btrain",
    "yolo": r"\byolo\b|\bdetect",
    "galvo": r"\bgalvo\b|\bhelios\b",
    "camera": r"\bcamera\b|\bcam\b|\bcsi\b",
    "phase1": r"\bphase\s*1\b|\bsweep\b|\bfov\b",
    "phase2": r"\bphase\s*2\b|\bstereo\b|\btrack",
    "docs": r"\bclaude\.md\b|\bchangelog\b|\bproject_status\b|\bdocs?\b",
    "git": r"\bgit\b|\bcommit\b|\bpr\b",
    "skills": r"\bskill\b|/insights|/onboard",
    "ui": r"\bui\b|\bstyling\b|\btheme\b|\bcolor",
}


def _parse_timestamp(text: str) -> datetime | None:
    m = TS_RE.search(text)
    if not m:
        return None
    raw = m.group(1).strip()
    for fmt in (
        "%A, %b %d, %Y, %I:%M %p (UTC-6)",
        "%A, %B %d, %Y, %I:%M %p (UTC-6)",
    ):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _extract_user_query(text: str) -> str:
    m = USER_QUERY_RE.search(text)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    cleaned = TS_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "\n".join(parts)


def _tool_entries(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    out: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "tool_use" or item.get("name") or item.get("toolName"):
            out.append(item)
    return out


@dataclass
class SessionStats:
    session_id: str
    project_slug: str
    path: Path
    mtime: float
    user_turns: int = 0
    assistant_turns: int = 0
    tool_calls: Counter = field(default_factory=Counter)
    user_words: list[int] = field(default_factory=list)
    corrections: int = 0
    topics: Counter = field(default_factory=Counter)
    files_touched: Counter = field(default_factory=Counter)
    first_timestamp: datetime | None = None
    user_queries: list[str] = field(default_factory=list)
    is_subagent: bool = False


def _iter_transcripts(root: Path, include_subagents: bool) -> list[Path]:
    files: list[Path] = []
    for path in root.glob("**/agent-transcripts/**/*.jsonl"):
        if not include_subagents and "subagents" in path.parts:
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _project_slug(path: Path) -> str:
    parts = path.parts
    try:
        idx = parts.index("projects")
        return parts[idx + 1]
    except (ValueError, IndexError):
        return "unknown"


def _parse_session(path: Path) -> SessionStats | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    stats = SessionStats(
        session_id=path.parent.name,
        project_slug=_project_slug(path),
        path=path,
        mtime=path.stat().st_mtime,
        is_subagent="subagents" in path.parts,
    )
    try:
        for line in path.open(encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            role = row.get("role")
            msg = row.get("message") or {}
            content = msg.get("content")
            if role == "user":
                text = _message_text(content)
                if not text:
                    continue
                stats.user_turns += 1
                ts = _parse_timestamp(text)
                if ts and stats.first_timestamp is None:
                    stats.first_timestamp = ts
                query = _extract_user_query(text)
                stats.user_queries.append(query[:500])
                stats.user_words.append(len(query.split()))
                if CORRECTION_RE.search(query):
                    stats.corrections += 1
                for topic, pat in TOPIC_KEYWORDS.items():
                    if re.search(pat, query, re.I):
                        stats.topics[topic] += 1
            elif role == "assistant":
                stats.assistant_turns += 1
                for tool in _tool_entries(content):
                    name = tool.get("name") or tool.get("toolName") or "unknown"
                    stats.tool_calls[name] += 1
                    inp = tool.get("input") or {}
                    if isinstance(inp, dict):
                        for key in ("path", "command", "pattern"):
                            val = inp.get(key)
                            if isinstance(val, str):
                                for m in PATH_RE.findall(val):
                                    if "node_modules" not in m and ".cursor-server" not in m:
                                        stats.files_touched[m] += 1
    except OSError:
        return None
    if stats.user_turns == 0 and stats.assistant_turns == 0:
        return None
    return stats


def _week_key(dt: datetime) -> str:
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def analyze(
    root: Path,
    *,
    project: str | None = None,
    days: int | None = None,
    include_subagents: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    now = datetime.now()
    sessions: list[SessionStats] = []
    for path in _iter_transcripts(root, include_subagents):
        if project and _project_slug(path) != project:
            continue
        parsed = _parse_session(path)
        if not parsed:
            continue
        if days is not None and parsed.first_timestamp:
            age = (now - parsed.first_timestamp).days
            if age > days:
                continue
        elif days is not None:
            age = (now.timestamp() - parsed.mtime) / 86400
            if age > days:
                continue
        sessions.append(parsed)
    sessions.sort(key=lambda s: s.mtime, reverse=True)
    if limit:
        sessions = sessions[:limit]

    if not sessions:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "root": str(root),
            "session_count": 0,
            "message": "No Cursor agent transcripts found matching filters.",
        }

    tools = Counter()
    topics = Counter()
    files = Counter()
    projects = Counter()
    weeks = Counter()
    user_words: list[int] = []
    corrections = 0
    subagent_sessions = 0

    for s in sessions:
        projects[s.project_slug] += 1
        tools.update(s.tool_calls)
        topics.update(s.topics)
        files.update(s.files_touched)
        user_words.extend(s.user_words)
        corrections += s.corrections
        if s.is_subagent:
            subagent_sessions += 1
        when = s.first_timestamp or datetime.fromtimestamp(s.mtime)
        weeks[_week_key(when)] += 1

    avg_user_words = sum(user_words) / len(user_words) if user_words else 0
    avg_tools = sum(sum(s.tool_calls.values()) for s in sessions) / len(sessions)
    avg_user_turns = sum(s.user_turns for s in sessions) / len(sessions)
    correction_rate = corrections / max(sum(s.user_turns for s in sessions), 1)

    short_prompts = sum(1 for w in user_words if w < 12)
    long_prompts = sum(1 for w in user_words if w > 80)

    # Simple trend: last 4 weeks vs prior 4 weeks session counts
    week_items = sorted(weeks.items())
    recent = sum(c for _, c in week_items[-4:])
    prior = sum(c for _, c in week_items[-8:-4]) if len(week_items) >= 5 else None

    patterns: list[dict[str, str]] = []
    top_tool, top_tool_n = tools.most_common(1)[0] if tools else ("none", 0)
    patterns.append(
        {
            "category": "Tool usage",
            "insight": f"Most-used agent tool is {top_tool} ({top_tool_n} calls across {len(sessions)} sessions).",
        }
    )
    if topics:
        t, n = topics.most_common(1)[0]
        patterns.append(
            {
                "category": "Focus areas",
                "insight": f"Top recurring topic in user prompts: {t} ({n} sessions mention it).",
            }
        )
    if avg_user_words:
        patterns.append(
            {
                "category": "Prompting",
                "insight": f"Avg user prompt length is {avg_user_words:.0f} words; {short_prompts} short (<12w), {long_prompts} long (>80w).",
            }
        )
    if correction_rate:
        patterns.append(
            {
                "category": "Friction",
                "insight": f"Correction/redirect language in ~{correction_rate * 100:.0f}% of user turns ({corrections} hits).",
            }
        )
    if files:
        f, n = files.most_common(1)[0]
        patterns.append(
            {
                "category": "Hot files",
                "insight": f"Most touched path: {f} ({n} tool references).",
            }
        )
    if subagent_sessions:
        patterns.append(
            {
                "category": "Delegation",
                "insight": f"{subagent_sessions} subagent transcript(s) — parallel/background work is in use.",
            }
        )

    trends: list[dict[str, str]] = []
    if prior is not None and prior > 0:
        delta_pct = ((recent - prior) / prior) * 100
        direction = "up" if delta_pct > 5 else "down" if delta_pct < -5 else "flat"
        trends.append(
            {
                "metric": "Sessions per 4 weeks",
                "direction": direction,
                "detail": f"{prior} -> {recent} ({delta_pct:+.0f}%)",
            }
        )
    elif week_items:
        trends.append(
            {
                "metric": "Sessions (available weeks)",
                "direction": "n/a",
                "detail": ", ".join(f"{w}:{c}" for w, c in week_items[-6:]),
            }
        )

    benchmarks = {
        "sessions_analyzed": len(sessions),
        "avg_tool_calls_per_session": round(avg_tools, 1),
        "avg_user_turns_per_session": round(avg_user_turns, 1),
        "avg_prompt_words": round(avg_user_words, 1),
        "correction_rate_pct": round(correction_rate * 100, 1),
    }

    recent_sessions = [
        {
            "id": s.session_id,
            "project": s.project_slug,
            "when": (s.first_timestamp or datetime.fromtimestamp(s.mtime)).strftime(
                "%Y-%m-%d"
            ),
            "user_turns": s.user_turns,
            "tools": sum(s.tool_calls.values()),
            "preview": (s.user_queries[0][:120] + "…") if s.user_queries else "",
        }
        for s in sessions[:8]
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "filters": {
            "project": project,
            "days": days,
            "include_subagents": include_subagents,
            "limit": limit,
        },
        "session_count": len(sessions),
        "projects": dict(projects.most_common()),
        "tools": dict(tools.most_common(15)),
        "topics": dict(topics.most_common()),
        "files": dict(files.most_common(10)),
        "patterns": patterns,
        "trends": trends,
        "benchmarks": benchmarks,
        "recent_sessions": recent_sessions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=CURSOR_ROOT,
        help="Cursor projects root (default: ~/.cursor/projects)",
    )
    parser.add_argument("--project", help="Filter to one project slug (e.g. mnt-ssd)")
    parser.add_argument("--days", type=int, help="Only sessions within N days")
    parser.add_argument(
        "--include-subagents",
        action="store_true",
        help="Include subagent transcripts",
    )
    parser.add_argument("--limit", type=int, help="Max sessions to analyze")
    parser.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON (default: compact)"
    )
    args = parser.parse_args()
    data = analyze(
        args.root.expanduser(),
        project=args.project,
        days=args.days,
        include_subagents=args.include_subagents,
        limit=args.limit,
    )
    indent = 2 if args.pretty else None
    json.dump(data, sys.stdout, indent=indent)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
