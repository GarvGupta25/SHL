import json
import traceback
from router import GEMINI_URL, ROUTER_SYSTEM_PROMPT
from llm_client import call_with_retry, extract_text, safe_parse_json

payload = {
    "system_instruction": {"parts": [{"text": ROUTER_SYSTEM_PROMPT}]},
    "contents": [
        {
            "role": "user",
            "parts": [
                {
                    "text": "CONVERSATION:\nUSER: Hiring a Java developer with Spring and SQL experience. What assessments should I use?"
                }
            ],
        }
    ],
    "generationConfig": {
        "responseMimeType": "application/json",
    },
}

print("Calling Gemini router...")

try:
    response = call_with_retry(GEMINI_URL, payload, retries=0, timeout=20)
    print("\nRAW RESPONSE:")
    print(json.dumps(response, indent=2)[:5000])

    text = extract_text(response)
    print("\nTEXT:")
    print(text)

    parsed = safe_parse_json(text)
    print("\nPARSED:")
    print(json.dumps(parsed, indent=2))

except Exception as e:
    print("\nERROR TYPE:", type(e).__name__)
    print("ERROR:", e)
    traceback.print_exc()