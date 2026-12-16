"""Strict repo-aware weak priority label mapper enforcing approved CF5 isolation.

Applies:
1. Global portable aliases from `data/priority_map.yaml::mapping`.
2. Strictly repository-scoped aliases from `data/priority_map.yaml::repo_scoped_mapping`
   matched ONLY when `repo_full_name.strip().lower()` matches the configured repository.
3. Deterministic precedence `P0 > P1 > P2 > P3` on multi-level conflicts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from triage import CANONICAL_PRIORITIES
from triage.config import PriorityMapConfig, load_all_configs

_PRIORITY_RANK: dict[str, int] = {lvl: idx for idx, lvl in enumerate(CANONICAL_PRIORITIES)}


@dataclass(frozen=True)
class PriorityLabelMatch:
    """Auditable result of mapping a single issue's raw labels to weak priority `P0`..`P3`."""

    canonical_priority: str | None
    matched_levels: tuple[str, ...]
    matched_global_aliases: tuple[str, ...]
    matched_repo_scoped_aliases: tuple[str, ...]
    has_conflict: bool


class PriorityLabelMapper:
    """Precompiled deterministic mapper enforcing CF5 global + repo-scoped priority isolation."""

    def __init__(self, priority_map: PriorityMapConfig | None = None) -> None:
        self.config = priority_map or load_all_configs().priority_map
        self._global_lookup: dict[str, str] = {}
        for lvl in CANONICAL_PRIORITIES:
            for alias in self.config.mapping.get(lvl, ()):
                self._global_lookup[alias.strip().lower()] = lvl

        self._repo_lookup: dict[str, dict[str, str]] = {}
        for repo_slug, repo_levels in self.config.repo_scoped_mapping.items():
            repo_key = repo_slug.strip().lower()
            inner: dict[str, str] = {}
            for lvl, aliases in repo_levels.items():
                for alias in aliases:
                    inner[alias.strip().lower()] = lvl
            self._repo_lookup[repo_key] = inner

    def map_labels(
        self,
        repo_full_name: str,
        raw_labels: Sequence[str],
    ) -> PriorityLabelMatch:
        """Map raw GitHub labels strictly using global + repo-isolated CF5 lookups."""
        repo_key = repo_full_name.strip().lower()
        scoped_table = self._repo_lookup.get(repo_key, {})

        matched_levels_set: set[str] = set()
        global_hits: list[str] = []
        scoped_hits: list[str] = []

        for raw in raw_labels:
            norm = str(raw).strip().lower()
            if not norm:
                continue
            if norm in self._global_lookup:
                lvl = self._global_lookup[norm]
                matched_levels_set.add(lvl)
                if norm not in global_hits:
                    global_hits.append(norm)
            elif norm in scoped_table:
                lvl = scoped_table[norm]
                matched_levels_set.add(lvl)
                if norm not in scoped_hits:
                    scoped_hits.append(norm)

        if not matched_levels_set:
            return PriorityLabelMatch(
                canonical_priority=None,
                matched_levels=(),
                matched_global_aliases=(),
                matched_repo_scoped_aliases=(),
                has_conflict=False,
            )

        ordered_levels = tuple(sorted(matched_levels_set, key=lambda lvl: _PRIORITY_RANK[lvl]))
        return PriorityLabelMatch(
            canonical_priority=ordered_levels[0],
            matched_levels=ordered_levels,
            matched_global_aliases=tuple(global_hits),
            matched_repo_scoped_aliases=tuple(scoped_hits),
            has_conflict=len(ordered_levels) > 1,
        )


def map_priority_labels_strict(
    repo_full_name: str,
    raw_labels: Sequence[str],
    priority_map: PriorityMapConfig | None = None,
) -> PriorityLabelMatch:
    """Convenience single-call wrapper around `PriorityLabelMapper`."""
    return PriorityLabelMapper(priority_map).map_labels(repo_full_name, raw_labels)
