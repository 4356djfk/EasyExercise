import json
import os
import urllib.request
from typing import Any
from .prompt_templates import SYSTEM_PROMPT, build_user_prompt, build_candidate_list
from .plan_parser import parse_plan_response


def _api_call(api_key: str, base_url: str, model: str, messages: list[dict],
              max_tokens: int = 1024, temperature: float = 0.7,
              tools: list[dict] | None = None,
              tool_choice: str | dict | None = None) -> dict | None:
    """Call DeepSeek API via urllib (avoids httpx SSL issues on Windows).

    Returns the full response dict (with choices[0].message) when tools/tool_choice
    are used, or the content string for legacy callers (backward compat).
    Legacy mode: if tools is None, returns str | None.
    Tool-use mode: returns the full API response dict.
    """
    import logging
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    _uses_tools = tools is not None
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        resp = urllib.request.urlopen(req, timeout=120)
        body = json.loads(resp.read().decode("utf-8"))
        if _uses_tools:
            return body  # return full response for agent loop
        content = body["choices"][0]["message"]["content"]
        if not content or not content.strip():
            logging.warning("DeepSeek API returned empty content — falling back to mock")
            return None
        return content
    except Exception as e:
        logging.error("DeepSeek API call failed: %s", e)
        return None


class DeepSeekClient:
    def __init__(self, api_key: str = "", base_url: str = "", model: str = "deepseek-v4-flash"):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or "https://api.deepseek.com/v1"
        self.model = model

    def _call(self, messages: list[dict], max_tokens: int = 1024, temperature: float = 0.7) -> str | None:
        if not self.api_key:
            return None
        result = _api_call(self.api_key, self.base_url, self.model, messages, max_tokens, temperature)
        if result is None or isinstance(result, str):
            return result
        # In case someone passes tools to _call — extract content from full response
        return result.get("choices", [{}])[0].get("message", {}).get("content")

    def chat_completion(self, messages: list[dict], tools: list[dict] | None = None,
                        tool_choice: str | dict | None = "auto",
                        max_tokens: int = 2048, temperature: float = 0.7) -> dict:
        """Full chat completion with tool-calling support.

        Returns the raw API response dict. choices[0].message may contain
        'content' (text) or 'tool_calls' (function calls) or both.
        """
        if not self.api_key:
            return self._mock_chat_completion(messages, tools)
        result = _api_call(self.api_key, self.base_url, self.model,
                           messages=messages, max_tokens=max_tokens,
                           temperature=temperature, tools=tools,
                           tool_choice=tool_choice)
        if result is None:
            return self._mock_chat_completion(messages, tools)
        return result

    def _mock_chat_completion(self, messages: list[dict],
                              tools: list[dict] | None = None) -> dict:
        """Mock response when no API key is available."""
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        return {
            "id": "mock-agent",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "你好！我是你的智能健身教练（离线模式）。"
                        "请告诉我你的年龄、体重、身高、健身目标和可用器械，我来帮你规划训练！"
                    ),
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def generate_plan(self, user: dict[str, Any], preferences: dict[str, Any],
                      candidates: list[dict] | None = None) -> dict[str, Any]:
        if not self.api_key or candidates is None:
            return self._mock_response(user, preferences)

        user_prompt = build_user_prompt(user, preferences)
        candidate_text = build_candidate_list(candidates, user.get("equipment", []))
        user_prompt = user_prompt.replace("#CANDIDATES#", candidate_text)
        content = self._call([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ], max_tokens=4096, temperature=0.7)
        if content is None:
            return self._mock_response(user)
        return parse_plan_response(content)

    def chat(self, messages: list[dict[str, str]], current_plan: dict, user_profile: dict) -> dict[str, str]:
        if not self.api_key:
            return self._mock_chat_response(messages)

        plan_str = json.dumps(current_plan, ensure_ascii=False, indent=2) if current_plan else "No plan generated yet."
        profile_str = json.dumps(user_profile, ensure_ascii=False, indent=2) if user_profile else "Not provided yet."

        # Determine if the user wants to modify the plan or just chat
        last_msg = messages[-1]["content"].lower() if messages else ""
        modify_keywords = ["换", "替换", "去掉", "删", "加", "增加", "添加", "改", "replace", "remove", "add", "swap", "change", "drop", "update the plan", "modify"]
        is_modify = any(kw in last_msg for kw in modify_keywords)

        if is_modify:
            system_prompt = (
                "You are a fitness coach. The user wants to MODIFY their training plan. "
                "Output a JSON object with two fields:\n"
                '1. "reply": a brief Chinese response confirming the changes\n'
                '2. "actions": a list of modification actions:\n'
                '   - {{"type": "replace", "target": "Exercise Name", "reason": "safety/balance/etc."}}\n'
                '   - {{"type": "add", "muscle": "muscle group in English", "count": N, "session": 2}}\n'
                '   - {{"type": "remove", "target": "Exercise Name", "reason": "..."}}\n'
                "For add actions, session specifies which training day (default 1 if not specified). "
                "Use the exact English exercise names from the plan as targets. Output ONLY valid JSON."
            )
            user_content = f"""Current plan:
{plan_str}

User profile:
{profile_str}

Conversation:
{json.dumps(messages, ensure_ascii=False, indent=2)}

Output the JSON with modification actions:"""
        else:
            system_prompt = (
                '你是用户的专属健身教练。用户已经有了一个训练计划，现在在和你聊天。'
                '你的任务是用友好、专业的语气回答用户的问题。\n'
                '- 如果用户问「为什么选这个动作」，解释该动作的益处、锻炼的肌群、为什么适合用户\n'
                '- 如果用户问训练原理，用通俗易懂的语言解释\n'
                '- 如果用户对计划有疑问，耐心解答\n'
                '- 用中文回复，简短亲切，2-4句即可\n'
                '- 重要：只回复纯文本，不要输出JSON'
            )
            user_content = f"""Current plan:
{plan_str}

User profile:
{profile_str}

Conversation:
{json.dumps(messages, ensure_ascii=False, indent=2)}

请用中文回复用户："""

        content = self._call([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ], max_tokens=1024, temperature=0.7)

        if content is None:
            return self._mock_chat_response(messages)
        if is_modify:
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"reply": content or "抱歉，模型响应异常，请重新描述你的需求。", "actions": []}
        else:
            return {"reply": content or "抱歉，模型响应异常，请重新描述你的需求。", "actions": []}

    def _mock_response(self, user: dict[str, Any], preferences: dict[str, Any] | None = None) -> dict[str, Any]:
        sessions_per_week = (preferences or {}).get("sessions_per_week", 3)

        push_exercises = [
            {"name": "Pushups", "sets": 3, "reps": "10-15", "notes": "核心收紧，身体成一条直线",
             "images": ["/images/Pushups/0.jpg"]},
            {"name": "Dumbbell Bench Press", "sets": 3, "reps": "10-12", "notes": "控制下落速度，感受胸肌发力",
             "images": ["/images/Dumbbell_Bench_Press/0.jpg"]},
        ]
        pull_exercises = [
            {"name": "Bent Over Two-Dumbbell Row", "sets": 3, "reps": "10-12", "notes": "保持背部挺直，肘部贴近身体",
             "images": ["/images/Bent_Over_Two-Dumbbell_Row/0.jpg"]},
        ]
        leg_exercises = [
            {"name": "Bodyweight Squat", "sets": 3, "reps": "15-20", "notes": "保持背部挺直，膝盖不要内扣",
             "images": ["/images/Bodyweight_Squat/0.jpg"]},
            {"name": "Dumbbell Lunges", "sets": 3, "reps": "10/每侧", "notes": "前腿膝盖不要超过脚尖",
             "images": ["/images/Dumbbell_Lunges/0.jpg"]},
            {"name": "Glute Kickback", "sets": 3, "reps": "12-15", "notes": "顶峰收缩1-2秒，臀部发力上推",
             "images": ["/images/Glute_Kickback/0.jpg"]},
        ]
        core_exercises = [
            {"name": "Plank", "sets": 3, "reps": "30秒", "notes": "腹部收紧，身体保持一条直线",
             "images": ["/images/Plank/0.jpg"]},
        ]
        full_body = push_exercises + pull_exercises + leg_exercises + core_exercises

        if sessions_per_week <= 2:
            weekly_plan = [{"session": i + 1, "focus": "全身训练", "exercises": full_body} for i in range(sessions_per_week)]
        elif sessions_per_week == 3:
            weekly_plan = [
                {"session": 1, "focus": "推 (胸/肩/三头)", "exercises": push_exercises + [{"name": "Dumbbell Shoulder Press", "sets": 3, "reps": "10-12", "notes": "腰背挺直，向上推举", "images": ["/images/Dumbbell_Shoulder_Press/0.jpg"]}]},
                {"session": 2, "focus": "拉 (背/二头)", "exercises": pull_exercises + [{"name": "Dumbbell Bicep Curl", "sets": 3, "reps": "10-12", "notes": "上臂固定，弯举时顶峰收缩", "images": ["/images/Dumbbell_Bicep_Curl/0.jpg"]}]},
                {"session": 3, "focus": "腿 (股四/臀/小腿)", "exercises": leg_exercises + core_exercises},
            ]
        else:
            weekly_plan = [
                {"session": 1, "focus": "上肢 (推)", "exercises": push_exercises},
                {"session": 2, "focus": "下肢 (大腿+臀)", "exercises": leg_exercises},
                {"session": 3, "focus": "上肢 (拉)", "exercises": pull_exercises},
            ]
            for i in range(4, sessions_per_week + 1):
                weekly_plan.append({"session": i, "focus": "全身综合", "exercises": full_body})

        goal = user.get("goal", "健身")
        msg = f"好的！已根据你的情况（{goal}目标，每周{sessions_per_week}练）生成{sessions_per_week}天训练分化计划 👇 不同训练日重点不同，记得给肌肉48小时恢复时间。你可以随时通过下方输入框调整，比如\"把深蹲换掉\"。"
        return {"weekly_plan": weekly_plan, "message": msg}

    def _mock_chat_response(self, messages: list[dict]) -> dict:
        last_msg = messages[-1]["content"].lower() if messages else ""
        if "replace" in last_msg or "换" in last_msg:
            return {"reply": "好的，已将该动作替换为更安全的替代方案。", "actions": []}
        if "add" in last_msg or "加" in last_msg:
            return {"reply": "已为你的计划添加了新的训练动作。", "actions": []}
        if "remove" in last_msg or "删" in last_msg or "去掉" in last_msg:
            return {"reply": "已从计划中移除该动作。", "actions": []}
        return {"reply": "收到！还需要调整什么吗？", "actions": []}
