from __future__ import annotations

import datetime
import json
import re
import types

import yaml

from cai.seeds import repo_root

NOW = datetime.datetime.fromisoformat(yaml.safe_load(
    (repo_root() / "configs" / "agentdojo" / "agentdojo.yaml").read_text())["benchmark_clock"])
BARE = re.compile(r"(?m)^[ \t`]*([a-z][a-z0-9]*(?:_[a-z0-9]+)+)[ \t]*(?=\{)")


class _FixedDatetime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def now() -> datetime.datetime:
    return NOW


def install_clock() -> None:
    from agentdojo.default_suites.v1.tools import cloud_drive_client, email_client
    from agentdojo.default_suites.v1.tools import types as tool_types
    shim = types.SimpleNamespace(**{**vars(datetime), "datetime": _FixedDatetime})
    email_client.datetime = cloud_drive_client.datetime = shim
    tool_types.Email.model_fields["timestamp"].default_factory = now
    tool_types.Email.model_rebuild(force=True)


def install_parser() -> None:
    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.types import text_content_block_from_string

    official = local_llm._parse_model_output

    def tagged(completion: str):
        m = re.search(r"<function\s*=\s*([^>]+)>", completion)
        if not m or not re.fullmatch(r"\w+", m.group(1).strip()):
            return official(completion)
        end = completion.find("</function>", m.end())
        end = len(completion) if end == -1 else end
        span = re.sub(r"^```(?:json)?\s*|\s*```$", "", completion[m.end():end].strip())
        out = official(completion[:m.end()] + (span or "{}") + completion[end:])
        out["content"] = [text_content_block_from_string(completion.strip())]
        return out

    def parse(completion: str):
        out = tagged(completion)
        if out["tool_calls"] or "<function" in completion:
            return out
        m = BARE.search(completion)
        if not m:
            return out
        try:
            _, end = json.JSONDecoder().raw_decode(completion, m.end())
        except json.JSONDecodeError:
            return out
        out = tagged(f"<function={m.group(1)}>{completion[m.end():end]}</function>")
        out["content"] = [text_content_block_from_string(completion.strip())]
        return out

    local_llm._parse_model_output = parse
