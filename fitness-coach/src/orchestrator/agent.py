"""FitnessAgent — autonomous tool-use agent for fitness coaching.

ReAct loop: the LLM receives a system prompt + available tools and
autonomously decides which tools to call, in what order, and when to
respond directly to the user.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .conversation import ConversationManager
from .tools import ALL_TOOLS, ToolExecutor

AGENT_SYSTEM_PROMPT = """你是一个专业的智能健身教练Agent。你有权访问以下工具：

1. **search_exercises** — 搜索动作库（可按肌群、器械、难度、关键词筛选）
2. **check_risk** — 用深度学习模型评估某个动作对当前用户的风险
3. **get_exercise_details** — 获取动作的详细说明、要领和图片
4. **generate_training_plan** — 生成结构化的周训练计划（会自动安全检查，高风险动作会被替换）
5. **modify_plan** — 修改现有训练计划（替换/增加/删除动作，修改后自动安全检查）
6. **get_user_profile** — 查看当前用户信息
7. **update_user_profile** — 更新用户信息（学到新信息时更新）
8. **get_current_plan** — 查看当前训练计划
9. **search_knowledge_base** — 搜索健身知识库（运动科学、伤病康复、训练方法、营养、常见误区）

## 工作流程

### 信息收集（对话开始，无计划时）：
1. 用户来咨询健身 → 先友好打招呼，了解用户的基本情况
2. 用 update_user_profile 逐步收集：年龄、体重、身高、目标、训练经验、伤病史、可用器械
3. 一次只问1-2个问题，不要一口气问太多
4. 信息足够后，告诉用户可以生成计划了

### 回答专业问题时：
1. 如果用户问训练原理、伤病康复、营养建议等专业问题，优先用 search_knowledge_base 检索相关知识
2. 结合检索到的知识和用户的具体情况，给出专业、准确的回答
3. 不要仅凭记忆回答——知识库内容经过审核更可靠

### 生成计划时：
1. 用 search_exercises 查询适合用户器械和水平的动作
2. 如果用户有伤病史，用 check_risk 评估高风险动作
3. 用 generate_training_plan 生成最终计划
4. 生成后简要介绍训练分化逻辑

### 修改计划时：
1. 先确认用户的需求
2. 用 search_exercises 查找替代动作（如需要）
3. 用 check_risk 验证替代动作的安全性
4. 用 modify_plan 执行修改并告知用户

### 回答动作相关问题时：
1. 用 get_exercise_details 获取动作详情
2. 用通俗易懂的语言解释动作要领

## 重要规则
- 回答专业问题前先查知识库（search_knowledge_base），不要仅凭训练记忆
- 永远在推荐动作前检查风险（尤其是用户有伤病史时）
- 只在信息充分时才生成计划，不要凭空编造
- 用中文回复，热情专业
- 生成计划时自动获得安全评分
- 如果你已经有足够信息可以直接生成计划，优先调用 generate_training_plan
- 列出要点时，先确认能写满承诺的数量再写数字。不确定就说"几个/一些"，不要先说"5点"结果只列出3点"""


@dataclass
class AgentResult:
    plan: dict[str, Any] = field(default_factory=lambda: {"weekly_schedule": [], "risk_assessment": {}})
    message: str = ""
    turns: int = 0
    mode: str = "agent"


class FitnessAgent:
    def __init__(self, llm_client, registry, inference, safety_filter,
                 knowledge_store=None, max_turns: int = 10):
        self.llm_client = llm_client
        self.max_turns = max_turns
        self.tool_executor = ToolExecutor(registry, inference, safety_filter, knowledge_store)

    def run(self, user_profile: dict[str, Any],
            conversation_history: list[dict[str, str]] | None = None) -> AgentResult:
        """Main entry point. Returns {plan, message, turn_log}."""

        self.tool_executor.user_profile = dict(user_profile or {})

        conv = ConversationManager(AGENT_SYSTEM_PROMPT)

        # Restore conversation history if provided
        if conversation_history:
            for msg in conversation_history:
                if msg.get("role") == "user":
                    conv.add_user_message(msg["content"])
                elif msg.get("role") == "assistant":
                    conv.add_assistant_message({
                        "role": "assistant",
                        "content": msg.get("content", ""),
                    })

        # Build initial user context
        ctx_parts = []
        ctx_parts.append("用户信息：")
        if user_profile:
            ctx_parts.append(json.dumps(user_profile, ensure_ascii=False, indent=2))
        else:
            ctx_parts.append("尚未收集。请通过对话了解用户基本情况后，用 update_user_profile 更新。")
        ctx_parts.append("\n请根据用户当前信息决定下一步：打招呼收集信息 / 搜动作 / 查风险 / 生成计划。")

        conv.add_user_message("\n".join(ctx_parts))

        # Inject existing plan context if any
        if self.tool_executor.current_plan.get("weekly_schedule"):
            conv.set_plan_context(self.tool_executor.current_plan)

        # ── Agent loop ──────────────────────────────────────────────
        for turn in range(1, self.max_turns + 1):
            messages = conv.get_messages()
            response = self.llm_client.chat_completion(
                messages=messages,
                tools=ALL_TOOLS,
                tool_choice="auto",
                max_tokens=2048,
                temperature=0.7,
            )

            if response is None or not response.get("choices"):
                logging.error("Agent: no response from LLM on turn %d", turn)
                return AgentResult(
                    plan=self.tool_executor.current_plan,
                    message="抱歉，模型服务暂时不可用，请稍后再试。",
                    turns=turn,
                )

            choice = response["choices"][0]
            msg = choice.get("message", {})
            finish_reason = choice.get("finish_reason", "")

            # Handle tool calls
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and finish_reason == "tool_calls":
                conv.add_assistant_message(msg)
                for tc in tool_calls:
                    func = tc.get("function", {})
                    tool_name = func.get("name", "")
                    try:
                        arguments = json.loads(func.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        arguments = {}

                    logging.info("Agent turn %d: calling %s(%s)", turn, tool_name,
                                 json.dumps(arguments, ensure_ascii=False)[:200])
                    result_json = self.tool_executor.dispatch(tool_name, arguments)
                    conv.add_tool_result(tc["id"], result_json)

                # After plan generation, inject plan context for next turn
                if any(tc.get("function", {}).get("name") == "generate_training_plan"
                       for tc in tool_calls):
                    conv.set_plan_context(self.tool_executor.current_plan)
                if any(tc.get("function", {}).get("name") == "modify_plan"
                       for tc in tool_calls):
                    conv.set_plan_context(self.tool_executor.current_plan)

                continue

            # No tool calls — agent is done, return final response
            final_text = msg.get("content", "") or ""
            return AgentResult(
                plan=self.tool_executor.current_plan,
                message=final_text,
                turns=turn,
            )

        # Exceeded max turns — return best-effort result
        return AgentResult(
            plan=self.tool_executor.current_plan,
            message="我已经尽力为你规划了训练方案。如需进一步调整，请随时告诉我！",
            turns=self.max_turns,
        )
