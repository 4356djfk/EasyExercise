# 健身教练 Chat UI 设计文档

> **日期:** 2026-05-26
> **状态:** 待实现

## 概述

为现有 Fitness Coach Agent 添加聊天式 Web 界面。用户通过内嵌表单填写基本信息，获取训练计划后可通过自然语言对话调整计划。前后端分离架构。

**用户故事：** 打开页面 → 填写身体状况 → AI 生成训练计划（带风险色标） → 对话式调整（"把深蹲换掉"） → 获得最终安全计划

---

## 技术栈

| 层 | 技术 | 理由 |
|---|---|---|
| 前端框架 | React 18 | 生态最大，组件丰富 |
| 构建工具 | Vite | 零配置，HMR 极快 |
| 样式 | CSS Modules | 够用不复杂 |
| 状态管理 | React useReducer + Context | 聊天状态单一，无需 Redux |
| HTTP | fetch | 无额外依赖 |
| 后端 | 现有 FastAPI | 新增 1 个 `/api/v1/chat` 端点 |

---

## 项目结构

```
fitness-coach/
├── src/                         # 后端 (不动)
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py            # +/chat 端点
│   │   ├── schemas.py           # +聊天相关 schema
│   │   └── middleware.py
│   ├── classifier/
│   ├── llm/
│   │   └── deepseek_client.py   # +chat 方法
│   └── orchestrator/
│       └── pipeline.py
├── frontend/                    # 新增
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── App.module.css
│       ├── main.jsx
│       ├── components/
│       │   ├── ChatContainer.jsx
│       │   ├── ChatContainer.module.css
│       │   ├── MessageBubble.jsx
│       │   ├── MessageBubble.module.css
│       │   ├── ProfileForm.jsx
│       │   ├── ProfileForm.module.css
│       │   ├── PlanCard.jsx
│       │   ├── PlanCard.module.css
│       │   ├── ExerciseItem.jsx
│       │   ├── ExerciseItem.module.css
│       │   ├── RiskBadge.jsx
│       │   ├── RiskBadge.module.css
│       │   ├── ChatInput.jsx
│       │   └── ChatInput.module.css
│       ├── hooks/
│       │   └── useChat.js
│       └── api/
│           └── client.js
├── tests/
│   └── test_chat.py            # 新增 chat 端点测试
├── data/
└── models/
```

---

## 消息类型设计

```typescript
type MessageType = "text" | "form" | "plan" | "loading";
type RiskLevel = "safe" | "caution" | "high";

interface Message {
  id: string;
  role: "bot" | "user";
  type: MessageType;
  content: string | PlanData;  // text/loading 用 string, form/plan 用 object
  timestamp: number;
}

interface Exercise {
  name: string;
  sets: number;
  reps: string;
  notes: string;
  risk: RiskLevel;
  probability: number;
  replaced?: boolean;          // 是否被替换
  replacement?: string;        // 替代动作名
  images?: string[];
}

interface PlanData {
  exercises: Exercise[];
  overallRisk: RiskLevel;
  replacedCount: number;
}
```

---

## 状态流转

```
[页面加载]
    │
    ▼
[Bot: 欢迎 + FormCard]
    用户填写表单 → submitProfile()
    │
    ▼
[Bot: "正在生成..."]
    POST /api/v1/training-plan
    │
    ▼
[Bot: PlanCard]  ← 带风险色标
    │
    ├── 用户输入自然语言 → sendMessage(text)
    │   POST /api/v1/chat
    │   ▼
    │   [Bot: "已调整" + PlanCard(更新)]
    │
    └── 循环调整直到满意
```

---

## 组件树

```
App
 └── ChatContainer           ← 消息列表，自动滚底
      ├── MessageBubble ×N    ← 根据 type 分发渲染
      │    ├── type=text     → 纯文本气泡，支持 Markdown
      │    ├── type=form     → ProfileForm (内嵌采集卡片)
      │    ├── type=plan     → PlanCard
      │    │   ├── RiskBadge ×1 (整体风险)
      │    │   └── ExerciseItem ×N (动作+风险色标)
      │    └── type=loading  → 打字动画 "..."
      └── ChatInput           ← 输入框 + 发送按钮
```

---

## 新增 API: POST /api/v1/chat

**请求：**
```json
{
  "messages": [
    {"role": "bot", "content": "已生成训练计划：6个动作，整体风险安全"},
    {"role": "user", "content": "把深蹲换掉，我膝盖不好"},
    {"role": "bot", "content": "好的，请确认：用腿举替换深蹲？"},
    {"role": "user", "content": "可以"}
  ],
  "current_plan": { ... },
  "user_profile": { ... }
}
```

**响应：**
```json
{
  "message": "已将深蹲替换为腿举 ✅，新计划共6个动作，整体风险安全。",
  "plan": {
    "weekly_schedule": [ ... ],
    "risk_assessment": { ... }
  }
}
```

**处理流程：**
```
对话历史 + 当前计划 + 用户信息
        │
        ▼
   DeepSeek LLM          ← 解析意图 + 生成自然语言回复
        │
        ▼
   Orchestrator          ← 执行修改 (替换/新增/删除)
        │
        ▼
   SafetyFilter          ← 重新评分 + 必要时替换
        │
        ▼
   返回 {message, plan}
```

**意图解析：** LLM 从对话历史中提取修改指令，结构化输出：
```json
{
  "reply": "已将深蹲替换为腿举",
  "actions": [
    {"type": "replace", "target": "深蹲", "reason": "用户膝盖不好"},
    {"type": "add", "muscle": "chest", "count": 2}
  ]
}
```

---

## 风险色标设计

| 风险等级 | 颜色 | 十六进制 | 视觉效果 |
|---------|------|---------|---------|
| SAFE | 绿 | `#22c55e` | 绿色左边框，正常显示 |
| CAUTION | 黄 | `#eab308` | 黄色左边框，附风险说明 |
| HIGH (已替换) | 红 | `#ef4444` | 红色左边框 + 删除线 + 替代动作 |

---

## 错误处理

| 场景 | 处理 |
|------|------|
| API 超时 (30s) | "请求超时，请重试" + 重试按钮 |
| LLM 返回格式错误 | "模型响应异常，已使用规则引擎兜底" |
| 网络断开 | "网络连接失败，检查后端是否运行" |
| 表单校验失败 | 红色边框 + 错误提示文本 |

---

## 测试策略

| 测试类型 | 覆盖 |
|---------|------|
| 组件单元测试 | ProfileForm 验证、PlanCard 渲染、RiskBadge 颜色 |
| Hook 测试 | useChat 状态转换 |
| 集成测试 | /api/v1/chat 端点 |
| E2E (手工) | 完整流程：表单 → 计划 → 对话调整 |

---

## 自审清单

- [x] 无 TBD/TODO
- [x] 组件职责清晰，每个组件一个文件
- [x] API 请求/响应格式完整
- [x] 错误场景覆盖
- [x] 与现有后端兼容（新增端点，不动旧代码）
