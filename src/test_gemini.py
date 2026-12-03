import os
import time

import httpx

KEY = os.environ["GEMINI_API_KEY"]
PRICE = {  # USD per 1M tokens (input, output incl. thinking), list prices from the Gemini pricing page
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash": (1.50, 9.00),
}
PROMPTS = [
    "what is 17 times 23",
    "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed for the whole trip in km/h? Answer with just the number.",
    "Question: Which of the following is the primary function of the mitochondria?\nA. Protein synthesis\nB. ATP production\nC. Lipid storage\nD. DNA replication\n\nAnswer with just the letter (A, B, C, or D).",
]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


def call(model, prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": 4096}}
    t0 = time.time()
    r = httpx.post(URL.format(model), headers={"x-goog-api-key": KEY}, json=body, timeout=120)
    lat = time.time() - t0
    try:
        j = r.json()
    except Exception:
        j = {}
    if r.status_code != 200:
        err = j.get("error", {})
        return f"HTTP {r.status_code} {err.get('status')} | {str(err.get('message'))[:200]}"
    cand = (j.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    u = j.get("usageMetadata", {})
    pt, ct, th = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount", 0)
    pi, po = PRICE[model]
    cost = (pt * pi + (ct + th) * po) / 1e6
    return f"finish={cand.get('finishReason')} prompt={pt} answer={ct} thinking={th} cost=${cost:.6f} {lat:.1f}s | {text.strip()[:50]!r}"


for model in PRICE:
    print(f"== {model}")
    for i, p in enumerate(PROMPTS, 1):
        print(f"  prompt {i}: {call(model, p)}")
        time.sleep(4)
