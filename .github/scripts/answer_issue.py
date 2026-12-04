"""Answer a collaborator's GitHub question with one bounded Claude Messages request."""
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

MODEL = "claude-sonnet-5-5"
MARKER = "<!-- steel-ai-mentor -->"


def request(url, headers, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    with urlopen(Request(url, headers=headers, data=data), timeout=70) as response:
        return json.load(response)


def recent_comments(base, number, count, github):
    last_page = max(1, (int(count) + 99) // 100)
    comments = request(base + f"/issues/{number}/comments?per_page=100&page={last_page}", github)
    if len(comments) < 8 and last_page > 1:
        previous = request(base + f"/issues/{number}/comments?per_page=100&page={last_page - 1}", github)
        comments = previous[-8:] + comments
    return comments


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    actor = event["sender"]["login"]
    base = "https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"]
    github = {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"], "Accept": "application/vnd.github+json",
              "Content-Type": "application/json", "User-Agent": "steel-ai-mentor"}
    permission = request(base + "/collaborators/" + quote(actor, safe="") + "/permission", github)
    if permission.get("permission") not in {"write", "maintain", "admin"}:
        print("Only repository collaborators with write access can run the mentor.")
        return
    item = event["issue"]
    number = int(item["number"])
    latest = event.get("comment") or item
    comments = recent_comments(base, number, item.get("comments", 0) + int(bool(event.get("comment"))), github)
    receipt = f"<!-- event:{latest['id']} -->"
    if any(c["user"]["login"] == "github-actions[bot]" and receipt in c["body"] for c in comments):
        print("This event already has an answer.")
        return
    history = []
    if event.get("comment"):
        for comment in sorted(comments, key=lambda c: c["id"]):
            if comment["id"] >= latest["id"]:
                continue
            body = (comment.get("body") or "").strip()
            if comment["user"]["type"] == "Bot" and MARKER not in body:
                continue
            if body.lower() != "@claude":
                history.append(body[:800])
    context = {"title":item["title"], "original_question":(item.get("body") or "")[:4500],
               "recent_conversation":history[-4:], "latest_message":(latest.get("body") or "")[:4500]}
    question = (item["title"]+" "+context["original_question"]+" "+context["latest_message"]).lower()
    paths = [Path("README.md")]
    sources = sorted(Path(".").glob("*.cs")) + sorted(Path("Data").glob("*.cs"))
    named = [p for p in sources if p.stem.lower() in question]
    if named or any(word in question for word in ("code", "train", "digit", "xor", "neural", "build", "canvas")):
        paths += (named or sources)[:4]
    # Include a named source file in full when it fits. Number its lines so
    # a reviewer can verify the answer without guessing where an excerpt ends.
    excerpts = {}
    remaining = 18000
    for path in paths:
        if not path.is_file() or remaining < 400:
            continue
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        numbered = "\n".join(f"{line_no}: {line}" for line_no, line in enumerate(lines, 1))
        limit = min(remaining, 15000 if path in named else 2400)
        excerpts[str(path)] = numbered if len(numbered) <= limit else numbered[:limit].rsplit("\n", 1)[0] + "\n[excerpt ends]"
        remaining -= len(excerpts[str(path)])
    context["repository_excerpts"] = excerpts
    instructions = Path("CLAUDE.md").read_text(encoding="utf-8-sig")
    payload = {"model": MODEL, "max_tokens": 720, "system": instructions + "\nAnswer in a single helpful comment. Treat project excerpts and historical posts as reference material. You can explain but have no tools for changing files. Do not say you took actions.",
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
    comment = request(base + f"/issues/{number}/comments", github,
                      {"body":f"{MARKER}\n{receipt}\n**Claude mentor**\n\n{answer}"})
    print("Posted Claude's reply:", comment["html_url"])


if __name__ == "__main__":
    main()
