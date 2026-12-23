"""Large JSON answers, kept as a workspace file and read back in parts.

A social or search provider returns raw objects: one page of posts can run
to hundreds of thousands of characters, of which a question needs a few
hundred. Returned whole, an agent keeps only the first 100,000 characters of
a tool result, and a few such answers push everything earlier, the loaded
skill included, out of its conversation (docs-internal/errors.md, entry 28).

So a node that calls such a provider hands its answer to
:meth:`SavedJson.deliver`. A small answer comes back whole; a longer one is
written to the workflow's workspace as indented JSON, and the caller gets a
reference to the file (the ``FileRef`` every node passes around), a preview
of its shape, and a note that names the node's own ``read_result``
operation. That operation is :meth:`SavedJson.read`: it pages through the
file and returns only the fields asked for, so an agent with no file or
shell tool can still read every row, and nobody pays the provider twice.

Each node declares one :class:`SavedJson` (its folder and its tool's name)
and reads only that folder.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Sequence

from services.media.workspace import read_media_bytes, workspace_root, write_media

#: An answer up to this many characters of JSON is returned whole, and so is
#: a page read back from a saved one.
INLINE_LIMIT_CHARS = 20_000
PREVIEW_STRING_CHARS = 80

_EMPTY = (None, "", [], {})
_MISSING = object()


def value_at(value: Any, path: Any, default: Any = None) -> Any:
    """The value at a dotted path, list indices included (``tasks.0.id``)."""
    if not isinstance(path, str) or not path:
        return default
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isascii() and part.isdecimal() and int(part) < len(value):
            value = value[int(part)]
        else:
            return default
    return value


def preview_of(value: Any) -> Any:
    """The shape of an answer, with real values.

    Every list is cut to its first element followed by a count of the rest,
    empty values are left out and long strings are clipped. Paths in the
    preview are the paths in the saved file.
    """
    if isinstance(value, dict):
        return {key: preview_of(item) for key, item in value.items() if item not in _EMPTY}
    if isinstance(value, list):
        head = [preview_of(item) for item in value[:1]]
        return head + [f"... {len(value) - 1} more"] if len(value) > 1 else head
    if isinstance(value, str) and len(value) > PREVIEW_STRING_CHARS:
        return value[:PREVIEW_STRING_CHARS] + "..."
    return value


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


@dataclass(frozen=True)
class SavedJson:
    """One node's saved answers."""

    #: The workspace folder they are kept in.
    subdir: str
    #: The node's name in messages ("TikHub").
    provider: str
    #: The tool name an agent calls the node by.
    tool_name: str

    def deliver(self, ctx: Any, stem: str, data: Any) -> Dict[str, Any]:
        """Output fields for one answer: ``data`` when it is small, otherwise
        ``file`` (where the whole answer was saved), ``preview`` and ``note``."""
        size = _size(data)
        if size <= INLINE_LIMIT_CHARS:
            return {"data": data}
        ref = write_media(
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
            ctx=ctx,
            stem=stem,
            ext="json",
            mime_type="application/json",
            subdir=self.subdir,
        )
        return {
            "file": ref.model_dump(mode="json"),
            "preview": preview_of(data),
            "note": (
                f"The whole answer ({size:,} characters) is saved in the workspace at {ref.path}. "
                "preview shows its shape with real values: the first element of each list only, long strings clipped. "
                f"Use {self.tool_name} operation=read_result with file_path={ref.path}, a dotted result_path from the preview, "
                "and fields for the properties you need. Continue at next_offset to read more rows. It is free: "
                "do not repeat the call for data you already have."
            ),
        }

    def read(
        self, ctx: Any, file_path: str, result_path: str = "", fields: Sequence[str] = (), offset: int = 0, limit: int = 10
    ) -> Dict[str, Any]:
        """One page of a saved answer: ``data`` with ``total``, ``count`` and
        ``next_offset`` for a list, ``data`` alone for anything else."""
        from services.plugin import NodeUserError

        folder, _, filename = file_path.partition("/")
        if folder != self.subdir or not re.fullmatch(r"[A-Za-z0-9._-]+\.json", filename):
            raise NodeUserError(f"Use the file.path returned by {self.provider}, such as {self.subdir}/example.json.")
        result_dir = workspace_root(ctx).resolve() / self.subdir
        if result_dir.resolve() != result_dir:
            raise NodeUserError(f"The {self.provider} result folder must be inside this workflow's workspace.")
        _, payload = read_media_bytes(filename, workspace_dir=str(result_dir))
        try:
            value = json.loads(payload)
        except ValueError as exc:
            raise NodeUserError(f"This {self.provider} file does not contain a JSON answer.") from exc
        if result_path:
            value = value_at(value, result_path, _MISSING)
            if value is _MISSING:
                raise NodeUserError("result_path was not found. Use a dotted path from the saved answer's preview.")

        def project(item: Any) -> Any:
            if not fields:
                return item
            if not isinstance(item, dict):
                raise NodeUserError("fields selects properties of objects. Omit fields to read a scalar value.")
            return {key: selected for key in fields if (selected := value_at(item, key, _MISSING)) is not _MISSING}

        too_large = "The selected value is too large to return. Select a narrower result_path or fewer fields."
        if not isinstance(value, list):
            selected = project(value)
            if _size(selected) > INLINE_LIMIT_CHARS:
                raise NodeUserError(too_large)
            return {"data": selected}

        page = []
        used = 2  # enclosing brackets
        for item in value[offset : offset + limit]:
            selected = project(item)
            size = _size(selected) + (2 if page else 0)
            if used + size > INLINE_LIMIT_CHARS:
                if not page:
                    raise NodeUserError(too_large)
                break
            page.append(selected)
            used += size
        result: Dict[str, Any] = {"data": page, "total": len(value), "count": len(page)}
        if offset + len(page) < len(value):
            result["next_offset"] = offset + len(page)
        return result


__all__ = ["INLINE_LIMIT_CHARS", "PREVIEW_STRING_CHARS", "SavedJson", "preview_of", "value_at"]
