"""GitHub and Anthropic API helpers shared by the Steel AI mentor workflows."""
import json
import os
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

MODEL = "claude-sonnet-5-5"


def request(url, headers, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    with urlopen(Request(url, headers=headers, data=data), timeout=70) as response:
        return json.load(response)


def has_write_access(base, actor, github):
    permission = request(base + "/collaborators/" + quote(actor, safe="") + "/permission", github)
    return permission.get("permission") in {"write", "maintain", "admin"}


def ask_claude(instructions, context, max_tokens=720):
    payload = {"model": MODEL, "max_tokens": max_tokens, "system": instructions,
               "messages":[{"role":"user", "content":json.dumps(context, ensure_ascii=False)}]}
    try:
        response = request("https://api.anthropic.com/v1/messages",
                           {"x-api-key":os.environ["ANTHROPIC_API_KEY"], "anthropic-version":"2023-06-01",
                            "Content-Type":"application/json"}, payload)
    except HTTPError as exc:
        sys.exit(f"Anthropic Messages returned HTTP {exc.code}. Run Check Claude connection and review the workspace billing and limits.")
    answer = "\n\n".join(p["text"] for p in response.get("content", []) if p.get("type") == "text" and p.get("text","").strip())
    if not answer:
        sys.exit("Anthropic returned no text.")
    if response.get("stop_reason") == "max_tokens":
        answer += "\n\n_You can ask me to continue._"
    return answer
