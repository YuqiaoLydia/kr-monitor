"""Sub-agent with the call-free Join stopping rule (Join-stop).
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from agent_scaling.logger import logger

from .mas_subagent_kr import KRWorkerSubagent


@dataclass
class JoinStopConfig:
    tau: float = 0.20
    patience: int = 2
    min_depth: int = 4  # executed iterations required before a stop


_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with what when where which who whom whose why how do "
    "does did not no if then than so such about into over under between".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")
_GARBAGE_MARKERS = (
    "ask yourself",
    "**",
    "i began",
    "i conducted",
    "however",
    "ensure to",
    "which revealed",
    "did not yield",
)


def content_words(text: str) -> Set[str]:
    return {
        w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1
    }


def clean_queries(queries: List[str]) -> List[str]:
    """Drop empty, malformed and consecutively repeated queries."""
    out: List[str] = []
    prev = None
    for q in queries:
        s = q.strip()
        if not s or s[0] in ",.;:)":
            continue
        low = s.lower()
        if any(m in low for m in _GARBAGE_MARKERS):
            continue
        if len(content_words(s)) == 0:
            continue
        norm = " ".join(s.lower().split())
        if norm == prev:
            continue
        out.append(s)
        prev = norm
    return out


def extract_queries(node: Any) -> List[str]:
    """Collect the values of every "query" argument of a tool call."""
    out: List[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "query" and isinstance(v, str):
                out.append(v)
            else:
                out.extend(extract_queries(v))
    elif isinstance(node, list):
        for v in node:
            out.extend(extract_queries(v))
    return out


class JoinState:
    """Query-novelty state for one sub-agent in one round."""

    def __init__(self) -> None:
        self.seen_words: Set[str] = set()
        self.stall = 0

    def summary(self) -> str:
        return f"join stall={self.stall}"


class JoinWorkerSubagent(KRWorkerSubagent):
    """Worker sub-agent stopped by the Join rule, without knowledge updates."""

    def __init__(self, *args, join_stop: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.join_config = JoinStopConfig(**(join_stop or {}))

    def _new_round_state(self) -> JoinState:
        return JoinState()

    def _after_tool_call(
        self,
        state: JoinState,
        tool_name: str,
        tool_input: Dict[str, Any],
        messages: List[Any],
        iteration: int,
        curr_iteration: int,
    ) -> Optional[str]:
        if tool_name == "done":
            return None
        cfg = self.join_config
        queries = clean_queries(extract_queries(tool_input))
        if not queries:
            logger.info(
                f"Agent {self.agent_id} JOIN: no query at iter {iteration}, skipped"
            )
            return None

        words = content_words(" ".join(queries))
        novelty = len(words - state.seen_words) / len(words) if words else 0.0
        state.seen_words |= words
        state.stall = state.stall + 1 if novelty < cfg.tau else 0
        logger.info(
            f"Agent {self.agent_id} JOIN: novelty={novelty:.2f} "
            f"stall={state.stall} at iter {iteration}"
        )
        if iteration + 1 >= cfg.min_depth and state.stall >= cfg.patience:
            logger.info(
                f"Agent {self.agent_id}: JOIN stalled {state.stall}x "
                f"(>={cfg.patience}) -> STOP at iter {iteration}"
            )
            return "join_stagnation"
        return None
