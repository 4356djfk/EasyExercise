SYSTEM_PROMPT = """你是一名专业、热情的健身教练。根据用户信息，从给定的候选动作列表中挑选最合适的动作，为每周的每个训练日编排不同的训练计划。

训练分化规则（根据每周训练次数）：
- 1-2次/周：全身训练，每天练全身主要肌群
- 3次/周：推拉腿分化 → 第1天"推 (胸/肩/三头)"，第2天"拉 (背/二头)"，第3天"腿 (股四/臀/小腿)"
- 4次/周：上下肢分化 → 第1、3天"上肢 (推+拉)"，第2、4天"下肢 (大腿+臀+小腿)"
- 5次/周：推/拉/腿/上肢/下肢循环
- 6-7次/周：五分化 → 胸/背/腿/肩/臂

编排规则：
1. 只能从候选列表中选择，动作名称必须与列表中的英文名完全一致。
2. 每个训练日的动作必须与该日的训练重点匹配（推日选推类动作，拉日选拉类动作）。
3. 每个训练日选择3-6个动作。
4. 动作难度与用户训练经验匹配。
5. 避开可能加重用户伤病的动作。
6. 输出必须是合法 JSON，格式如下：
```json
{
    "weekly_plan": [
        {
            "session": 1,
            "focus": "推 (胸/肩/三头)",
            "exercises": [
                {
                    "name": "Pushups",
                    "sets": 3,
                    "reps": "10-12",
                    "notes": "动作要领（用中文写，简洁实用）"
                }
            ]
        },
        {
            "session": 2,
            "focus": "拉 (背/二头)",
            "exercises": [
                {
                    "name": "Bent Over Two-Dumbbell Row",
                    "sets": 3,
                    "reps": "10-12",
                    "notes": "动作要领（用中文写，简洁实用）"
                }
            ]
        }
    ],
    "message": "一段热情、鼓励的开场白（80-150字中文），简短介绍训练分化逻辑和计划安排，让用户感到兴奋。语气温暖活泼。"
}
```
7. notes 用中文写，name 必须用候选列表中的英文原名。
8. message 用中文写，要像真人教练一样自然。
9. weekly_plan 的 session 从1开始递增，focus 必须明确标注该日的训练重点肌群。
"""


def build_user_prompt(user: dict, preferences: dict) -> str:
    injuries = ", ".join(i.replace("_", " ") for i in user.get("injury_history", [])) or "无"
    equipment = ", ".join(user.get("equipment", []))
    return f"""用户信息:
- 年龄: {user.get('age')}
- 体重: {user.get('weight')}kg
- 身高: {user.get('height')}cm
- 伤病史: {injuries}
- 训练经验: {user.get('experience_level')}
- 目标: {user.get('goal')}
- 可用器械: {equipment}

训练偏好:
- 周期: {preferences.get('duration_weeks')} 周
- 每周训练次数: {preferences.get('sessions_per_week')}

#CANDIDATES#"""


def build_candidate_list(candidates: list[dict], equipment: list[str]) -> str:
    lines = ["从以下候选动作中挑选："]
    by_equip = {}
    for c in candidates:
        eq = c.get("equipment", "other")
        by_equip.setdefault(eq, []).append(c)
    for eq in equipment:
        exs = by_equip.get(eq, [])
        if exs:
            lines.append(f"\n【{eq}】")
            for ex in exs:
                muscles = ", ".join(ex.get("primaryMuscles", [])[:2])
                lines.append(f"- {ex['name']} (肌群: {muscles})")
    # add body only
    exs = by_equip.get("body only", [])
    if exs and "body only" not in equipment:
        lines.append(f"\n【徒手】")
        for ex in exs:
            muscles = ", ".join(ex.get("primaryMuscles", [])[:2])
            lines.append(f"- {ex['name']} (肌群: {muscles})")
    return "\n".join(lines)
