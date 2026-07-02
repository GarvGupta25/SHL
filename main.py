import logging
from fastapi import FastAPI
from pydantic import BaseModel
from router import route
from generate import generate_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl_agent")

app = FastAPI()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str | None = None


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
def health():
    return {"status": "ok"}


def _safe_response(reply: str, recommendations: list, end_of_conversation: bool) -> dict:
    """Every return path funnels through here, so the response schema is
    always valid even if something upstream misbehaves."""
    clean_recs = []
    for r in (recommendations or [])[:10]:
        if isinstance(r, dict) and r.get("name") and r.get("url"):
            clean_recs.append({
                "name": str(r["name"]),
                "url": str(r["url"]),
                "test_type": str(r.get("test_type") or ""),
            })
    return {
        "reply": str(reply or "").strip() or "Could you tell me more about the role you're hiring for?",
        "recommendations": clean_recs,
        "end_of_conversation": bool(end_of_conversation),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return _handle_chat(req)
    except Exception:
        logger.exception("Unhandled error in /chat")
        return _safe_response(
            "Sorry, I hit a snag processing that. Could you tell me a bit about the role and "
            "skills you're hiring for?",
            [], False,
        )


def _handle_chat(req: ChatRequest) -> dict:
    history = [{"role": m.role, "content": m.content} for m in req.messages]

    turn_count = len(history)
    is_near_limit = turn_count >= 7  # evaluator caps at 8; force a shortlist a turn early

    try:
        routing = route(history)
    except Exception:
        logger.exception("route() failed")
        routing = {
            "intent": "clarify",
            "constraints": {"role_or_title": None, "seniority": None,
                             "skills_mentioned": [], "named_assessments": []},
            "has_enough_context": False,
        }

    intent = routing["intent"]
    constraints = routing["constraints"]
    has_context = routing["has_enough_context"] or is_near_limit

    if intent == "legal_or_policy":
        return _safe_response(
            "I can help you select assessments, but I can't advise on legal requirements, "
            "compliance laws (like HIPAA or EEOC), or HR policy. Please check with your legal "
            "or compliance team for that. I'm happy to help pick the right assessment though.",
            [], False,
        )

    if intent == "off_topic":
        return _safe_response(
            "I'm an SHL assessment assistant, so I can only help with finding and comparing SHL "
            "assessments. What role or skill are you hiring for?",
            [], False,
        )

    # 4. Clarify (not enough info)
    if (intent == "clarify" or (not has_context and intent not in ["compare", "refine"])) and not is_near_limit:
        return _safe_response(_clarifying_question(constraints), [], False)

    try:
        result = generate_response(history, constraints, intent=intent)
    except Exception:
        logger.exception("generate_response() failed")
        return _safe_response(
            "I'm having trouble putting together recommendations right now. Could you tell me "
            "a bit more about the role, or try again shortly?",
            [], False,
        )

    reply = result.get("reply", "")
    recommendations = result.get("recommendations", [])
    end_of_conversation = result.get("end_of_conversation", False)

    if is_near_limit:
        reply = "We're at the end of this conversation, so here's the best shortlist based on what we've discussed: " + reply
        end_of_conversation = True

    return _safe_response(reply, recommendations, end_of_conversation)


def _clarifying_question(constraints: dict) -> str:
    have_role = bool(constraints.get("role_or_title"))
    have_skill = bool(constraints.get("skills_mentioned"))

    if not have_role and not have_skill:
        return "Happy to help find the right assessment. Could you tell me a bit about the role you're hiring for?"
    if not have_role:
        return "What role or job title is this assessment for?"
    if not have_skill:
        return f"What skill or competency should the assessment for a {constraints['role_or_title']} role focus on?"
    return "Could you share a bit more detail so I can find the best match?"