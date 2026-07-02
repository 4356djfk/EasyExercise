import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import APIRouter, Request
from api.schemas import (TrainingPlanRequest, TrainingPlanResponse, RiskAssessment,
                         ChatRequest, ChatResponse, AgentPlanResponse, AgentChatResponse)

router = APIRouter(prefix="/api/v1")


@router.post("/training-plan", response_model=TrainingPlanResponse, status_code=200)
async def generate_training_plan(request: TrainingPlanRequest, req: Request):
    orch = req.app.state.orchestrator
    result = orch.generate_plan(
        request.user.model_dump(), request.preferences.model_dump()
    )
    return {"plan": result["plan"], "message": result.get("message", "")}


@router.post("/chat", response_model=ChatResponse)
async def chat_with_coach(request: ChatRequest, req: Request):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    user_profile = request.user_profile.model_dump() if request.user_profile else None
    current_plan = request.current_plan or {}

    llm = req.app.state.llm
    orch = req.app.state.orchestrator

    # If no plan yet, just have a conversation — don't run the full pipeline
    has_plan = bool(current_plan.get("weekly_schedule"))

    if not has_plan:
        # Lightweight: LLM-only conversation to collect user info
        system = (
            "你是一个专业的智能健身教练。用户还没有生成训练计划。"
            "你的任务是通过自然对话了解用户的身体状况（年龄、体重、身高、目标、训练经验、伤病史、可用器械），"
            "然后引导用户填写表单来生成个性化训练计划。"
            "请用友好、鼓励的语气回复。回复使用中文。"
            "回复要简短，一次只问1-2个问题。"
            "重要：当你推荐具体动作时，请在中文名后用括号附上英文名，例如：俯卧撑 (Pushups)、深蹲 (Bodyweight Squat)。"
            "这样系统可以自动匹配动作图片展示给用户。"
        )
        msgs = [{"role": "system", "content": system}] + messages
        import logging
        logging.info("Chat messages count: %d, last: %s", len(msgs),
                     messages[-1]["content"][:50] if messages else "empty")
        content = llm._call(msgs, max_tokens=512, temperature=0.8)
        if content:
            reply = content
        else:
            logging.warning("LLM returned None, falling back to mock")
            reply = _mock_greeting(messages)
        suggestions = _extract_exercise_suggestions(reply, req.app.state.registry)
        return {"message": reply, "plan": current_plan, "suggestions": suggestions}

    # Has plan: run the full adjustment pipeline
    result = orch.adjust_plan(user_profile, current_plan, messages)
    if "suggestions" not in result:
        result["suggestions"] = []
    return result


def _mock_greeting(messages):
    last = messages[-1]["content"] if messages else ""
    if any(w in last for w in ["你好", "hi", "hello", "嗨"]):
        return "你好！我是你的智能健身教练。请告诉我你的年龄、体重和健身目标，我来帮你制定训练计划。"
    if any(w in last for w in ["动作", "推荐", "训练", "exercise", "workout", "增肌", "减脂"]):
        return ("根据你的情况，我推荐以下徒手动作：俯卧撑 (Pushups) 练胸肌、"
                "自重深蹲 (Bodyweight Squat) 练腿、平板支撑 (Plank) 强化核心。"
                "每个动作做3组，每组10-15次。你觉得怎么样？需要调整吗？")
    return "明白了！为了给你更好的训练建议，能告诉我你的年龄和体重吗？"


def _extract_exercise_suggestions(reply: str, registry) -> list[dict]:
    """Scan the LLM reply for exercise names and match against the database."""
    import re
    suggestions = []
    seen = set()

    # Priority 1: Terms in parentheses — almost certainly exact exercise names
    paren_terms = re.findall(r'\(([A-Za-z][A-Za-z0-9\s\-\/]+)\)', reply)
    for term in paren_terms:
        match = registry.find_by_name(term.strip())
        if match and match["name"].lower() not in seen:
            seen.add(match["name"].lower())
            suggestions.append(_make_suggestion(match))

    # Priority 2: Multi-word capitalized terms that exactly match an exercise
    cap_terms = set(re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+', reply))
    for term in cap_terms:
        if len(term) < 5:
            continue
        match = registry.find_by_name(term)
        if match and match["name"].lower() not in seen:
            seen.add(match["name"].lower())
            suggestions.append(_make_suggestion(match))

    # Priority 3: Single-word terms that exactly match a single-word exercise
    single_words = set(w.lower() for w in re.findall(r'[a-zA-Z]{4,}', reply))
    for word in single_words:
        match = registry.find_by_name(word)
        if match and match["name"].lower() not in seen:
            # Only accept single-word matches when the word is a significant part
            # of the exercise name (avoid matching "bench" to some other exercise)
            name_words = match["name"].lower().replace("-", " ").replace("_", " ").split()
            if len(name_words) == 1 or match["name"].lower() == word:
                seen.add(match["name"].lower())
                suggestions.append(_make_suggestion(match))

    return suggestions


def _make_suggestion(match: dict) -> dict:
    return {"name": match["name"], "images": [f"/images/{img}" for img in match.get("images", [])]}


@router.post("/risk-assessment", response_model=RiskAssessment)
async def assess_risk(request: TrainingPlanRequest, req: Request):
    registry = req.app.state.registry
    inference = req.app.state.inference

    user_dict = request.user.model_dump()
    all_ex = registry.loader.load_all()[:50]
    scores = []
    for ex in all_ex:
        r = inference.predict(user_dict, ex)
        scores.append({
            "action": ex["name"],
            "risk": r["risk"],
            "probability": r["probability"],
            "images": [f"/images/{img}" for img in ex.get("images", [])],
        })

    return RiskAssessment(
        overall_risk="safe" if all(s["risk"] != "high" for s in scores) else "caution",
        action_scores=scores,
        replaced_actions=[]
    )


@router.get("/actions")
async def list_actions(req: Request):
    registry = req.app.state.registry
    return {
        "total": len(registry.exercises),
        "actions": [
            {"id": ex["id"], "name": ex["name"],
             "primaryMuscles": ex.get("primaryMuscles", [])}
            for ex in registry.exercises
        ]
    }


# ==================== Agent-based endpoints ====================

@router.post("/agent/generate-plan", response_model=AgentPlanResponse)
async def agent_generate_plan(request: TrainingPlanRequest, req: Request):
    agent = req.app.state.agent
    result = agent.run(
        user_profile=request.user.model_dump(),
        conversation_history=None,
    )
    return {"plan": result.plan, "message": result.message,
            "turns": result.turns, "mode": result.mode}


@router.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: ChatRequest, req: Request):
    agent = req.app.state.agent
    history = [{"role": m.role, "content": m.content} for m in request.messages]
    user_profile = request.user_profile.model_dump() if request.user_profile else {}

    # Seed the agent's plan state with the frontend's current plan
    if request.current_plan:
        agent.tool_executor.current_plan = request.current_plan

    result = agent.run(
        user_profile=user_profile,
        conversation_history=history,
    )
    return {
        "message": result.message,
        "plan": result.plan,
        "modified": result.turns > 1,
        "suggestions": [],
        "turns": result.turns,
        "mode": result.mode,
    }


@router.get("/health")
async def health_check():
    return {"status": "ok", "version": "0.2.0"}
