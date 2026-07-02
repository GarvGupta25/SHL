import re, requests
from pathlib import Path

BASE = "http://127.0.0.1:8000"
SAMPLE_DIR = Path(r"C:\Users\Garv Gupta\OneDrive\Desktop\GenAI_SampleConversations")
URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[^/>]+/")
USER_RE = re.compile(r"\*\*User\*\*\s*>?\s*(.*?)(?=\n\s*\*\*Agent\*\*)", re.S)
AGENT_RE = re.compile(r"\*\*Agent\*\*\s*(.*?)(?=\n\s*### Turn|\Z)", re.S)

def clean_user(block):
    lines = []
    for line in block.strip().splitlines():
        line = line.strip()
        if line.startswith(">"):
            line = line[1:].strip()
        lines.append(line)
    return "\n".join(lines).strip()

def expected_urls(text):
    agents = AGENT_RE.findall(text)
    final = agents[-1] if agents else ""
    return list(dict.fromkeys(URL_RE.findall(final)))

def user_messages(text):
    return [clean_user(x) for x in USER_RE.findall(text)]

scores = []

for fp in sorted(SAMPLE_DIR.glob("C*.md"), key=lambda p: int(re.search(r"C(\d+)", p.stem).group(1))):
    text = fp.read_text(encoding="utf-8")
    expected = expected_urls(text)
    history = []
    final = None

    for msg in user_messages(text):
        history.append({"role": "user", "content": msg})
        r = requests.post(f"{BASE}/chat", json={"messages": history}, timeout=35)
        r.raise_for_status()
        final = r.json()
        history.append({"role": "assistant", "content": final["reply"]})
        if final.get("end_of_conversation"):
            break

    got = [x["url"] for x in final.get("recommendations", [])]
    hits = [u for u in expected if u in got[:10]]
    recall = len(hits) / len(expected) if expected else 0
    scores.append(recall)

    print(fp.name, "recall", round(recall, 3), "hits", len(hits), "/", len(expected))
    print("got:", [u.split("/view/")[1].strip("/") for u in got])
    print()

print("MEAN Recall@10:", round(sum(scores) / len(scores), 3))