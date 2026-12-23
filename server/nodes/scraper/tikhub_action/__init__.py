"""TikHub — the ``tikhubAction`` node, an SDK-backed social scraper "flattened like a CLI".

TikHub (https://api.tikhub.io) is a pay-per-request REST API over ~1000
scraping endpoints for TikTok, Douyin, Instagram, YouTube, Twitter/X,
Xiaohongshu, Bilibili, Kuaishou, Weibo, Reddit, Threads, LinkedIn and more.
Rather than one node per platform, this node exposes the SDK's own
``resource.method`` ids: ``list_endpoints`` discovers them (no network),
``describe`` returns TikHub's documentation for one, ``call`` invokes one
with keyword arguments, ``fetch_url`` is the hybrid share-URL parser, and
``account`` reports balance and daily usage.

A platform's raw answer is often hundreds of thousands of characters, so a
large one is saved to the workspace and returned as a file reference plus a
preview (``services/media/saved_json.py``), and ``read_result`` pages through
the saved file for free.

This module must not import ``tikhub`` at import time — every SDK touch
lives in :mod:`._sdk`, lazily, so the plugin registers and the credentials
modal validates even when the SDK is absent.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.logging import get_logger
from services.media import SavedJson
from services.node_output_schemas import register_output_schema
from services.plugin import ActionNode, NodeContext, NodeUserError, Operation, TaskQueue, coerce_blank_params
from services.ws_handler_registry import register_option_loader

from .._credentials import TikHubCredential
from ._docs import endpoint_docs
from ._sdk import (
    PLATFORMS,
    call_endpoint,
    list_endpoints as sdk_list_endpoints,
    load_tikhub_endpoints,
    make_client,
    resolve_endpoint,
    track_tikhub_usage,
)

logger = get_logger(__name__)

#: Answers over the inline limit, kept under ``<workspace>/tikhub/`` for read_result.
SAVED = SavedJson(subdir="tikhub", provider="TikHub", tool_name="tikhub_action")

_CALL = {"displayOptions": {"show": {"operation": ["call"]}}}
_LIST = {"displayOptions": {"show": {"operation": ["list_endpoints"]}}}
_ENDPOINT = {"displayOptions": {"show": {"operation": ["call", "describe"]}}}
_PLATFORM = {"displayOptions": {"show": {"operation": ["call", "describe", "list_endpoints"]}}}
_FETCH_URL = {"displayOptions": {"show": {"operation": ["fetch_url"]}}}
_READ_RESULT = {"displayOptions": {"show": {"operation": ["read_result"]}}}

_FETCH_URL_ENDPOINT = "hybrid_parsing.video_data"
_USER_INFO_ENDPOINT = "tikhub_user.get_user_info"
_USER_USAGE_ENDPOINT = "tikhub_user.get_user_daily_usage"

_DOCS_UNAVAILABLE = (
    "TikHub's documentation could not be loaded just now, so only the parameter names and types are shown. Run describe again shortly."
)
_ROUTE_UNPUBLISHED = (
    "This route is not in TikHub's published API document, so it has probably been retired. "
    "Find a current endpoint with operation=list_endpoints."
)


class TikHubActionParams(BaseModel):
    operation: Literal["call", "list_endpoints", "describe", "fetch_url", "account", "read_result"] = "call"

    platform: Literal[PLATFORMS] = Field(
        default="all",
        description="Platform filter for the endpoint dropdown and for list_endpoints.",
        json_schema_extra=_PLATFORM,
    )
    # ``str`` rather than a Literal on purpose: the LLM may pass any id the
    # SDK knows, and the dropdown is only a convenience over the same string.
    endpoint: str = Field(
        default="",
        description="Endpoint id as <resource>.<method> (a /api/v1/... path or full API URL also works).",
        json_schema_extra={
            "placeholder": "douyin_web.fetch_one_video",
            "dynamicOptions": True,
            "loadOptionsMethod": "tikhubEndpoints",
            "loadOptionsDependsOn": ["platform"],
            **_ENDPOINT,
        },
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description='Keyword arguments for the endpoint as a JSON object (describe documents them). Batch POST endpoints take {"body": [...]}.',
        json_schema_extra={"editor": "json", "rows": 6, **_CALL},
    )

    search: str = Field(
        default="",
        description="Case-insensitive substring over endpoint id, summary and route.",
        json_schema_extra={"placeholder": "one_video", **_LIST},
    )
    limit: int = Field(
        default=100,
        ge=1,
        le=2000,
        description="The most endpoints or saved result rows to return.",
        json_schema_extra={"displayOptions": {"show": {"operation": ["list_endpoints", "read_result"]}}},
    )

    url: str = Field(
        default="",
        description="Share URL of a TikTok or Douyin post/video to parse.",
        json_schema_extra={"placeholder": "https://www.tiktok.com/@user/video/123", **_FETCH_URL},
    )
    minimal: bool = Field(
        default=False,
        description="Return the trimmed payload instead of the full platform response.",
        json_schema_extra=_FETCH_URL,
    )

    file_path: str = Field(
        default="",
        description="The saved answer's workspace-relative file.path, such as tikhub/example.json.",
        json_schema_extra=_READ_RESULT,
    )
    result_path: str = Field(
        default="",
        max_length=512,
        description="Dotted path from the preview, e.g. data.items or pagination_token. Empty selects the root.",
        json_schema_extra=_READ_RESULT,
    )
    fields: List[Annotated[str, Field(min_length=1, max_length=512)]] = Field(
        default_factory=list,
        max_length=32,
        description='Properties to return from each selected object, e.g. ["code", "play_count", "user.username"].',
        json_schema_extra={"editor": "json", "rows": 3, **_READ_RESULT},
    )
    offset: int = Field(
        default=0, ge=0, description="Start index for saved result rows. Continue at next_offset.", json_schema_extra=_READ_RESULT
    )

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, values: Any) -> Any:
        # The panel stores "" for cleared fields and renders ``params`` as
        # text; an LLM may also stringify the JSON object.
        return coerce_blank_params(cls, values, object_fields=("params",))

    @field_validator("fields", mode="before")
    @classmethod
    def _json_fields(cls, value: Any) -> Any:
        """The panel, and some models, supply the list as text."""
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except ValueError as exc:
            raise ValueError(f"fields must be a JSON list of names: {exc}") from exc


class TikHubActionOutput(BaseModel):
    operation: Optional[str] = None
    endpoint: Optional[str] = None
    path: Optional[str] = None
    url: Optional[str] = None
    # A call's payload: ``data`` whole when it is small, else ``file`` (a
    # serialized FileRef to the saved JSON) with ``preview`` and ``note``.
    data: Optional[Any] = None
    file: Optional[Dict[str, Any]] = None
    preview: Optional[Any] = None
    note: Optional[str] = None
    code: Optional[Any] = None
    router: Optional[str] = None
    platform: Optional[str] = None
    endpoints: Optional[List[Dict[str, Any]]] = None
    count: Optional[int] = None
    total: Optional[int] = None
    # read_result: where the next page of a saved list starts.
    next_offset: Optional[int] = None
    # describe
    http_method: Optional[str] = None
    summary: Optional[str] = None
    params: Optional[List[Dict[str, Any]]] = None
    description: Optional[str] = None
    account: Optional[Any] = None
    usage: Optional[Any] = None
    cost_usd: Optional[float] = None

    model_config = ConfigDict(extra="allow")


class TikHubActionNode(ActionNode):
    type = "tikhubAction"
    display_name = "TikHub"
    subtitle = "Social Scraper API"
    group = ("scraper", "tool")
    description = (
        "Scrape TikTok, Douyin, Instagram, YouTube, Twitter/X, Xiaohongshu, Bilibili and more "
        "through TikHub's ~1000-endpoint API — discover endpoints, read their documentation, call any of them, "
        "parse a share URL, read a saved result, or check the account"
    )
    component_kind = "square"
    tool_name = "tikhub_action"
    tool_description = (
        "Scrape public social-media data through TikHub (api.tikhub.io): TikTok, Douyin, Instagram, "
        "YouTube, Twitter/X, Xiaohongshu, Bilibili, Kuaishou, Weibo, Reddit, Threads, LinkedIn, Zhihu "
        "and more (~1000 endpoints). Flow: (1) operation=list_endpoints with platform (e.g. 'instagram') "
        "and a search term finds endpoint ids; (2) operation=describe with endpoint returns TikHub's "
        "documentation for it: what it returns, what each parameter means and accepts, its price; "
        "(3) operation=call with endpoint='<resource>.<method>' and params as a JSON object of keyword "
        'arguments, e.g. instagram_v2.search_reels {"keyword": "..."}. operation=fetch_url with url= '
        "parses a TikTok or Douyin share link. operation=account returns the account balance and daily "
        "usage. A small result comes back whole in data. A large one (most lists and full post objects) "
        "is saved to the workspace as JSON instead: file.path is where, and preview shows its shape with "
        "real values but only the first element of each list. Read the rest with operation=read_result: "
        "file_path=file.path, a dotted result_path from the preview (e.g. 'data.items'), fields for the "
        "properties you need, and offset=next_offset for more rows. It is free; do not call the endpoint "
        "again for data you already have. TikHub bills each successful call ($0.001 to about $0.01, see "
        "describe); list_endpoints, describe and read_result are free. "
        "Needs a TikHub API key in Credentials → TikHub."
    )
    handles = (
        {"name": "input-main", "kind": "input", "position": "left", "label": "Input", "role": "main"},
        {"name": "output-main", "kind": "output", "position": "right", "label": "Output", "role": "main"},
    )
    annotations = {"destructive": False, "readonly": True, "open_world": True}
    credentials = (TikHubCredential,)
    task_queue = TaskQueue.REST_API
    usable_as_tool = True
    # usable_as_tool auto-sets both hide flags unless declared. This node
    # stays wirable on the canvas through its declared `handles`; the
    # frontend reads the flags only for a spec with no handles.
    hide_input_handle = False
    hide_output_handle = False

    Params = TikHubActionParams
    Output = TikHubActionOutput

    @staticmethod
    def _shape(operation: str, **fields: Any) -> Dict[str, Any]:
        """``{"operation": ...}`` plus every kwarg that is not ``None``.

        Only ``None`` is dropped — an empty ``{}`` / ``[]`` ``data`` is a real
        answer from TikHub and must reach the panel.
        """
        shaped: Dict[str, Any] = {"operation": operation}
        shaped.update({k: v for k, v in fields.items() if v is not None})
        return shaped

    # ---- operations ------------------------------------------------------

    @Operation("call", cost={"service": "tikhub", "action": "call", "count": 1})
    async def call(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        endpoint = params.endpoint.strip()
        if not endpoint:
            raise NodeUserError(
                "endpoint is required (e.g. douyin_web.fetch_one_video). Use operation=list_endpoints to discover endpoint ids."
            )
        info = await resolve_endpoint(endpoint)
        async with make_client(ctx) as client:
            result = await call_endpoint(client, info, params.params)
        # Recorded before the payload is saved: the request is already billed.
        cost = await track_tikhub_usage(ctx, "call", info.path)
        return self._shape(
            "call",
            endpoint=info.endpoint,
            path=info.path,
            code=result["code"],
            router=result["router"],
            cost_usd=cost,
            **SAVED.deliver(ctx, info.endpoint, result["data"]),
        )

    @Operation("fetch_url", cost={"service": "tikhub", "action": "fetch_url", "count": 1})
    async def fetch_url(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        url = params.url.strip()
        if not url:
            raise NodeUserError("url is required (a share URL of the post or video to parse)")
        info = await resolve_endpoint(_FETCH_URL_ENDPOINT)
        kwargs: Dict[str, Any] = {"url": url}
        if params.minimal:
            kwargs["minimal"] = True
        async with make_client(ctx) as client:
            result = await call_endpoint(client, info, kwargs)
        cost = await track_tikhub_usage(ctx, "fetch_url", info.path)
        return self._shape(
            "fetch_url",
            url=url,
            endpoint=info.endpoint,
            path=info.path,
            code=result["code"],
            router=result["router"],
            cost_usd=cost,
            **SAVED.deliver(ctx, info.endpoint, result["data"]),
        )

    @Operation("read_result")
    async def read_result(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        # A page of an answer already paid for: no network, no billing.
        page = await asyncio.to_thread(SAVED.read, ctx, params.file_path, params.result_path, params.fields, params.offset, params.limit)
        return {"operation": "read_result", **page}

    @Operation("list_endpoints")
    async def list_endpoints(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        # Pure introspection — no network, no billing, no tracking.
        matches, total = await sdk_list_endpoints(platform=params.platform, search=params.search, limit=params.limit)
        return self._shape(
            "list_endpoints",
            platform=params.platform,
            count=len(matches),
            total=total,
            endpoints=[m.as_dict() for m in matches],
        )

    @Operation("describe")
    async def describe(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        # TikHub's public documentation: no key, no billing, no tracking.
        info = await resolve_endpoint(params.endpoint)
        docs = await endpoint_docs()
        doc = (docs or {}).get(info.path or "")
        described = info.as_dict()
        if doc:
            for param in described["params"]:
                param.update(doc["params"].get(param["name"], {}))
        return self._shape(
            "describe",
            **described,
            description=doc["description"] if doc else None,
            note=None if doc else _DOCS_UNAVAILABLE if docs is None else _ROUTE_UNPUBLISHED,
        )

    @Operation("account", cost={"service": "tikhub", "action": "account", "count": 1})
    async def account(self, ctx: NodeContext, params: TikHubActionParams) -> Any:
        info = await resolve_endpoint(_USER_INFO_ENDPOINT)
        usage: Any = None
        async with make_client(ctx) as client:
            account = (await call_endpoint(client, info, {}))["data"]
            try:
                usage_info = await resolve_endpoint(_USER_USAGE_ENDPOINT)
                usage = (await call_endpoint(client, usage_info, {}))["data"]
            except NodeUserError as exc:
                # Balance is the answer that matters; usage is a bonus.
                logger.warning("tikhub daily usage unavailable", error=str(exc))
        cost = await track_tikhub_usage(ctx, "account", info.path)
        return self._shape("account", account=account, usage=usage, cost_usd=cost)


register_option_loader("tikhubEndpoints", load_tikhub_endpoints)
register_output_schema(TikHubActionNode.type, TikHubActionOutput)

__all__ = ["TikHubActionNode", "TikHubActionOutput", "TikHubActionParams"]
