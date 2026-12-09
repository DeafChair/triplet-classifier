"""Canonical file naming for the labeled training triplets.

Layout::

    <dataset_root>/<day>/<label>/{day}_{field}[__{group}]_cand{cid:06d}_{label}.png

Why ``group`` exists
--------------------
One MHP field report aggregates every exposure of an observing night, and every
exposure numbers its own candidates from 1.  A file name that stops at
``{day}_{field}_cand{cid}`` therefore claims that two candidates from two
different exposures are the same sample.  That is wrong in three separate ways:

* the archiver overwrites one exposure's image with the other's;
* clearing a label deletes ``{day}_{field}_cand{cid}*`` across *every* label
  directory, so a real ``sn`` image can be destroyed by an unrelated ``bogus``;
* the trainers look label provenance up by ``(day, field, candidate_id)`` and
  reject the file as ``provenance_label_conflict`` when the two disagree -- a
  real target silently never enters the training set.

``group`` is the exposure identity: the observation session when it is known
(``M31CORE_exp300s_v002``, the string the reviewer sees in Station) and the NEW
frame id otherwise (``20260910_220247_M_31_693b998c3e``).  It is absent only for
files written before this contract, which stay readable as ``group == ""``.

``__`` separates field from group because field labels contain single
underscores (``M_31``, ``M31_16``) and never a double one.

Reading the archive back
------------------------
Naming alone is not enough: whoever deletes or moves a triplet has to find the
file first, and globbing a prefix cannot do it.  A label record written before
the group contract -- or by a migration that carried provenance forward without
carrying ``session`` -- has no group to glob with, while the file on disk does
carry one, so the prefix misses and the caller silently leaves the image behind
(``archive_correct remove``, ``StationReviewMixin._remove_labeled_triplets`` and
``auto_archive._remove_dataset_triplets`` all shipped that bug).
:func:`resolve_triplets` is the single answer to "which files are this sample":
it parses names, sweeps every label directory, and reports ambiguity instead of
guessing at it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

GROUP_SEPARATOR = "__"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_RUNS = re.compile(r"_{2,}")
_NAME_RE = re.compile(
    r"^(?P<day>\d{8})_(?P<field>.+?)"
    r"(?:" + re.escape(GROUP_SEPARATOR) + r"(?P<group>[A-Za-z0-9._-]+))?"
    r"_cand(?P<candidate_id>\d+)_(?P<label>sn|var|asteroid|bogus)"
    r"(?:_(?P<copy>\d+))?\.png$",
    re.IGNORECASE,
)


def group_slug(session: object) -> str:
    """Filesystem-safe group token for one exposure.

    Underscore runs collapse to one so the token can never contain the ``__``
    separator.  Both writers and readers slug the same way, so a record's
    ``session`` matches the group embedded in a file name.
    """
    text = _UNSAFE.sub("-", str(session or "").strip()).strip("-.")
    return _RUNS.sub("_", text).strip("-.")


def exposure_group(
    candidate: dict[str, Any] | None = None,
    *,
    session: str = "",
    pair_id: str = "",
) -> str:
    """Best available exposure identity for one candidate.

    Preference: an explicit session, the candidate's own ``session`` or
    ``chain_version`` (both carry the observation session), then the pair id's
    NEW-frame part, which is unique per exposure even when the session is
    unknown.
    """
    candidate = candidate if isinstance(candidate, dict) else {}
    for value in (
        session,
        candidate.get("session"),
        candidate.get("chain_version"),
    ):
        slug = group_slug(value)
        if slug:
            return slug
    raw_pair = str(pair_id or candidate.get("pair_id") or "").strip()
    if raw_pair:
        return group_slug(raw_pair.split("_minus_", 1)[0])
    return ""


def group_token(session: object, field: object = "") -> str:
    """Canonical exposure-group token embedded in file names and label records.

    A session that merely repeats the field (``M81_exp300s_v002`` in field
    ``M81``) is shortened to ``exp300s_v002``; the tile names that carry extra
    information (``M31CORE_exp300s_v002``) are kept whole.  Writers and readers
    both call this, so the token in a file name and the ``session`` field of the
    matching label record always agree.  Idempotent by construction.
    """
    slug = group_slug(session)
    prefix = group_slug(field)
    if prefix and slug.startswith(prefix + "_"):
        slug = slug[len(prefix) + 1:]
    return slug


def triplet_base(
    day: object,
    field: object,
    candidate_id: Any,
    label: object,
    *,
    group: str = "",
) -> str:
    """File stem (no extension) for one labeled triplet."""
    try:
        cid = int(candidate_id or 0)
    except (TypeError, ValueError):
        cid = 0
    parts = [str(day or "unknown"), str(field or "field")]
    head = "_".join(parts)
    token = group_token(group, field)
    if token:
        head = f"{head}{GROUP_SEPARATOR}{token}"
    return f"{head}_cand{cid:06d}_{str(label or 'label')}"


def triplet_prefix(
    day: object,
    field: object,
    candidate_id: Any,
    *,
    group: str | None = None,
) -> str:
    """Glob prefix for every archived copy of one candidate.

    ``group=None`` returns the pre-group prefix, which matches only files
    written before this contract (a group-bearing name has ``__`` where the
    legacy prefix expects ``_cand``).  Pass the candidate's group to build the
    prefix of exactly one exposure's copies.

    This answers "what is this sample named".  It is **not** a lookup: a caller
    that does not know the group cannot glob with it, and three call sites
    shipped exactly that bug.  Use :func:`resolve_triplets` to find files.
    """
    try:
        cid = int(candidate_id or 0)
    except (TypeError, ValueError):
        cid = 0
    head = f"{day}_{field or 'field'}"
    if group is None:
        return f"{head}_cand{cid:06d}"
    token = group_token(group, field)
    if token:
        head = f"{head}{GROUP_SEPARATOR}{token}"
    return f"{head}_cand{cid:06d}"


def parse_triplet_name(name: object) -> dict[str, Any] | None:
    """Parse a triplet file name, legacy names included (``group == ""``)."""
    match = _NAME_RE.match(str(name or "").split("/")[-1].split("\\")[-1])
    if not match:
        return None
    group = match.group("group") or ""
    return {
        "day": match.group("day"),
        "field": match.group("field"),
        "group": group,
        "candidate_id": int(match.group("candidate_id")),
        "label": match.group("label").lower(),
        "copy": int(match.group("copy") or 0),
        "has_group": bool(group),
    }


def _matched_info(
    name: object,
    *,
    day: object = "",
    field: object = "",
    candidate_id: Any = None,
    label: object = "",
    group: object = None,
) -> dict[str, Any] | None:
    """Parsed name of one archived copy, or ``None`` when it is not this sample.

    Shared by :func:`match_triplet` and :func:`resolve_triplets` so the matcher
    and the sweep can never drift apart.
    """
    info = parse_triplet_name(name)
    if info is None:
        return None
    if day and str(info["day"]) != str(day):
        return None
    if field and str(info["field"]) != str(field):
        return None
    if candidate_id is not None:
        try:
            wanted_id = int(candidate_id)
        except (TypeError, ValueError):
            return None
        if info["candidate_id"] != wanted_id:
            return None
    if label and str(info["label"]) != str(label).lower():
        return None
    if group is not None and info["group"] != group_token(group, field):
        return None
    return info


def match_triplet(
    name: object,
    *,
    day: object = "",
    field: object = "",
    candidate_id: Any = None,
    label: object = "",
    group: object = None,
) -> bool:
    """True when one file name is an archived copy of the requested sample.

    The identity of a sample is ``(day, field, candidate_id)``; ``label`` is one
    more optional filter, and an empty constraint is ignored.

    ``group`` selects the exposure:

    * ``None`` -- match any exposure.  The caller must then refuse an ambiguous
      result rather than pick one;
    * ``""`` -- match only the legacy, group-free names written before the
      contract;
    * anything else -- normalised with :func:`group_token` and compared with the
      group embedded in the name, so both a raw session
      (``M81_exp300s_v002``) and the token a label record stores
      (``exp300s_v002``) resolve to the same file.
    """
    return (
        _matched_info(
            name,
            day=day,
            field=field,
            candidate_id=candidate_id,
            label=label,
            group=group,
        )
        is not None
    )


class TripletResolution(NamedTuple):
    """Result of looking one sample up in the archive.

    ``status`` is ``"ok"`` (one exposure, or several legacy copies of it),
    ``"missing"`` (no file) or ``"ambiguous"`` (the identity exists under more
    than one exposure while the caller named none).
    ``groups`` lists the distinct exposure tokens found, ``""`` for group-free
    legacy names.
    """

    paths: tuple[Path, ...]
    status: str
    groups: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def resolve_triplets(
    dataset_root: str | Path,
    *,
    day: object,
    field: object,
    candidate_id: Any,
    label: object = "",
    group: object = None,
) -> TripletResolution:
    """Every archived PNG that belongs to one sample.

    Sweeps *every* label directory of ``<dataset_root>/<day>/`` -- a copy can
    survive under a label the sample no longer carries -- and matches on the
    parsed file name instead of a glob prefix, so it still finds the file when
    the caller has no group to glob with.

    Ambiguity is reported, never resolved by picking a file: two exposures that
    share ``(day, field, candidate_id)`` are told apart only by the group, and
    the copy the caller did not mean may be a real target.
    """
    day_dir = Path(dataset_root) / str(day or "")
    matches: list[Path] = []
    groups: list[str] = []
    if day and day_dir.is_dir():
        for label_dir in sorted(path for path in day_dir.iterdir() if path.is_dir()):
            for path in sorted(label_dir.glob("*.png")):
                info = _matched_info(
                    path.name,
                    day=day,
                    field=field,
                    candidate_id=candidate_id,
                    label=label,
                    group=group,
                )
                if info is None:
                    continue
                matches.append(path)
                if info["group"] not in groups:
                    groups.append(info["group"])
    if not matches:
        return TripletResolution((), "missing", ())
    distinct = tuple(token for token in groups if token)
    if group is None and len(distinct) > 1:
        return TripletResolution(tuple(matches), "ambiguous", distinct)
    return TripletResolution(tuple(matches), "ok", distinct)
