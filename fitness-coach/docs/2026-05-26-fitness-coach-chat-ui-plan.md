# 健身教练 Chat UI 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 Fitness Coach Agent 添加聊天式 React 前端 + 对话调整 API 端点

**Architecture:** React 18 + Vite 前端通过 fetch 调用现有 FastAPI 后端。新增 `/api/v1/chat` 端点接收对话历史+当前计划，通过 DeepSeek LLM 解析用户意图，Orchestrator 执行计划修改，返回自然语言回复+更新后的计划。

**Tech Stack:** React 18, Vite, CSS Modules, FastAPI, DeepSeek API, PyTorch

---

## 文件结构总览

```
fitness-coach/
├── src/
│   ├── api/
│   │   ├── routes.py            # +/chat 端点
│   │   └── schemas.py           # +ChatRequest, ChatResponse
│   ├── llm/
│   │   └── deepseek_client.py   # +chat() 方法
│   └── orchestrator/
│       └── pipeline.py          # +adjust_plan() 方法
├── frontend/                    # 全新创建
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
└── tests/
    └── test_chat.py             # 全新创建
```

---

### Task 1: Backend - Chat Schemas

**Files:**
- Modify: `src/api/schemas.py`

- [ ] **Step 1: Add ChatMessage, ChatRequest, ChatResponse schemas**

在 `src/api/schemas.py` 末尾追加：

```python

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    current_plan: dict
    user_profile: UserProfile


class ChatResponse(BaseModel):
    message: str
    plan: dict
```

- [ ] **Step 2: Run existing tests to verify no regression**

```bash
cd fitness-coach
python -m pytest tests/test_api/test_api.py -v
```

Expected: 5 passed

- [ ] **Step 3: Commit**

```bash
git add src/api/schemas.py
git commit -m "feat: add ChatMessage, ChatRequest, ChatResponse schemas"
```

---

### Task 2: Backend - DeepSeekClient Chat Method

**Files:**
- Modify: `src/llm/deepseek_client.py`

- [ ] **Step 1: Add `chat()` method to DeepSeekClient**

在 `generate_plan` 方法之后、`_mock_response` 之前插入：

```python
    def chat(self, messages: list[dict[str, str]], current_plan: dict, user_profile: dict) -> dict[str, str]:
        if self.client is None:
            return self._mock_chat_response(messages)

        system_prompt = (
            "You are a fitness coach assistant. The user has an existing training plan and wants to modify it "
            "through conversation. Your job: output a JSON object with two fields:\n"
            '1. "reply": a brief natural language response to the user (in the same language they used)\n'
            '2. "actions": a list of modification actions. Each action has a "type" field:\n'
            '   - {"type": "replace", "target": "exercise name", "reason": "..."}\n'
            '   - {"type": "add", "muscle": "muscle group", "count": N}\n'
            '   - {"type": "remove", "target": "exercise name", "reason": "..."}\n'
            "Output ONLY valid JSON, no markdown fences."
        )

        user_content = f"""Current plan:
{json.dumps(current_plan, ensure_ascii=False, indent=2)}

User profile:
{json.dumps(user_profile, ensure_ascii=False, indent=2)}

Conversation history:
{json.dumps(messages, ensure_ascii=False, indent=2)}

Output the JSON response:"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=1024,
            temperature=0.7,
        )
        content = response.choices[0].message.content or "{}"
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"reply": "Sorry, I had trouble understanding. Could you rephrase?", "actions": []}
```

在文件顶部确保 `import json` 已存在（当前文件未导入 json）。

- [ ] **Step 2: Add `_mock_chat_response` fallback**

在 `_mock_response` 方法之后追加：

```python
    def _mock_chat_response(self, messages: list[dict]) -> dict:
        last_msg = messages[-1]["content"].lower() if messages else ""
        if "replace" in last_msg or "换" in last_msg:
            return {"reply": "OK, I've replaced that exercise with a safer alternative.", "actions": []}
        if "add" in last_msg or "加" in last_msg:
            return {"reply": "I've added more exercises to your plan.", "actions": []}
        return {"reply": "Got it. Any other adjustments?", "actions": []}
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_llm/ -v
```

Expected: 5 passed

- [ ] **Step 4: Commit**

```bash
git add src/llm/deepseek_client.py
git commit -m "feat: add chat() method to DeepSeekClient"
```

---

### Task 3: Backend - Orchestrator Adjust Plan

**Files:**
- Modify: `src/orchestrator/pipeline.py`

- [ ] **Step 1: Add `adjust_plan()` and `_apply_actions()` methods**

在 `_build_action_scores` 方法之后追加：

```python
    def adjust_plan(self, user: dict[str, Any], current_plan: dict, messages: list[dict]) -> dict[str, Any]:
        parsed = self.llm_client.chat(messages, current_plan, user)
        reply = parsed.get("reply", "Plan updated.")
        actions = parsed.get("actions", [])

        raw_exercises = self._apply_actions(current_plan, actions)
        safe_exercises, replaced = self.safety_filter.filter(user, raw_exercises)

        preferences = {"sessions_per_week": len(current_plan.get("weekly_schedule", []))}
        new_plan = {
            "plan": {
                "weekly_schedule": self._build_schedule(safe_exercises, preferences),
                "risk_assessment": {
                    "overall_risk": self._overall_risk(safe_exercises, replaced),
                    "action_scores": self._build_action_scores(user, safe_exercises),
                    "replaced_actions": replaced,
                }
            }
        }
        return {"message": reply, "plan": new_plan["plan"]}

    def _apply_actions(self, current_plan: dict, actions: list[dict]) -> list[dict]:
        schedule = current_plan.get("weekly_schedule", [])
        exercises = []
        for session in schedule:
            exercises.extend(session.get("exercises", []))

        for action in actions:
            a_type = action.get("type", "")
            target = action.get("target", "").lower()
            if a_type == "remove":
                exercises = [e for e in exercises if e.get("name", "").lower() != target]
            elif a_type == "replace":
                for i, e in enumerate(exercises):
                    if e.get("name", "").lower() == target:
                        replacement = self._find_replacement_for_exercise(action.get("reason", ""), e)
                        if replacement:
                            exercises[i] = {
                                "name": replacement["name"],
                                "sets": e.get("sets", 3),
                                "reps": e.get("reps", "10-12"),
                                "notes": f"[Replaced: {action.get('reason', 'safety')}]",
                                "images": replacement.get("images", []),
                            }
            elif a_type == "add":
                muscle = action.get("muscle", "")
                count = action.get("count", 1)
                candidates = self.registry.get_by_muscle(muscle)
                added = 0
                for c in candidates:
                    if added >= count:
                        break
                    if not any(e.get("name", "") == c["name"] for e in exercises):
                        exercises.append({
                            "name": c["name"], "sets": 3, "reps": "10-12",
                            "notes": f"[Added: {muscle}]", "images": c.get("images", []),
                        })
                        added += 1

        return exercises

    def _find_replacement_for_exercise(self, reason: str, exercise: dict) -> dict | None:
        for muscle in exercise.get("primaryMuscles", exercise.get("primaryMuscles", [])):
            candidates = self.registry.get_by_muscle(muscle)
            for c in candidates:
                if c.get("id") != exercise.get("name", "").replace(" ", "_"):
                    return c
        return None
```

- [ ] **Step 2: Verify imports**

确认 `src/orchestrator/pipeline.py` 顶部已有 `from typing import Any`。

- [ ] **Step 3: Run orchestration tests**

```bash
python -m pytest tests/test_orchestrator/ -v
```

Expected: 2 passed

- [ ] **Step 4: Commit**

```bash
git add src/orchestrator/pipeline.py
git commit -m "feat: add adjust_plan with action-based modification to Orchestrator"
```

---

### Task 4: Backend - Chat Route

**Files:**
- Modify: `src/api/routes.py`

- [ ] **Step 1: Add `/chat` endpoint**

在 `routes.py` 文件中，`health_check` 之后追加：

```python
@router.post("/chat", response_model=ChatResponse)
async def chat_with_coach(request: ChatRequest):
    from orchestrator.pipeline import Orchestrator
    from orchestrator.action_registry import ActionRegistry
    from classifier.inference import RiskInference
    from llm.deepseek_client import DeepSeekClient

    registry = ActionRegistry(data_dir="data")
    inference = RiskInference(model_path="models/classifier.pt")
    llm = DeepSeekClient()
    orchestrator = Orchestrator(registry, inference, llm)

    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    result = orchestrator.adjust_plan(
        request.user_profile.model_dump(),
        request.current_plan,
        messages
    )
    return result
```

在文件顶部导入新 schema：

```python
from api.schemas import TrainingPlanRequest, TrainingPlanResponse, RiskAssessment, ChatRequest, ChatResponse
```

`routes.py` 顶部应改为：
```python
from api.schemas import TrainingPlanRequest, TrainingPlanResponse, RiskAssessment, ChatRequest, ChatResponse
```

- [ ] **Step 2: Verify routes.py imports are correct**

```bash
python -c "import sys; sys.path.insert(0,'src'); from api.routes import router; print('OK')"
```

Expected: OK

- [ ] **Step 3: Commit**

```bash
git add src/api/routes.py
git commit -m "feat: add POST /api/v1/chat endpoint"
```

---

### Task 5: Backend - Chat Endpoint Tests

**Files:**
- Create: `tests/test_chat.py`

- [ ] **Step 1: Write chat endpoint test**

创建 `tests/test_chat.py`：

```python
import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../src'))

os.environ["DEEPSEEK_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")

from api.main import app

client = TestClient(app)


class TestChat:
    def test_chat_returns_valid_response(self):
        payload = {
            "messages": [
                {"role": "bot", "content": "Here is your plan."},
                {"role": "user", "content": "Replace squats"}
            ],
            "current_plan": {
                "weekly_schedule": [{
                    "session": 1,
                    "exercises": [
                        {"name": "Barbell Squat", "sets": 3, "reps": "10", "notes": ""},
                        {"name": "Pushups", "sets": 3, "reps": "10", "notes": ""}
                    ]
                }]
            },
            "user_profile": {
                "age": 30, "weight": 75, "height": 175, "injury_history": [],
                "goal": "fitness", "equipment": ["body only"], "experience_level": "beginner"
            }
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "plan" in data
        assert "weekly_schedule" in data["plan"]
        assert "risk_assessment" in data["plan"]

    def test_chat_validation_rejects_missing_plan(self):
        payload = {
            "messages": [],
            "user_profile": {
                "age": 30, "weight": 75, "height": 175, "injury_history": [],
                "goal": "fitness", "equipment": [], "experience_level": "beginner"
            }
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == 422
```

- [ ] **Step 2: Run chat tests**

```bash
cd fitness-coach
python -m pytest tests/test_chat.py -v
```

Expected: 2 passed

- [ ] **Step 3: Run full test suite**

```bash
python -m pytest tests/ -v
```

Expected: 61 passed (59 + 2 new)

- [ ] **Step 4: Commit**

```bash
git add tests/test_chat.py
git commit -m "test: add chat endpoint integration tests"
```

---

### Task 6: Frontend - Project Scaffold

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/index.html`
- Create: `frontend/vite.config.js`
- Create: `frontend/src/main.jsx`

- [ ] **Step 1: Create package.json**

```json
{
  "name": "fitness-coach-frontend",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.3.1",
    "vite": "^5.4.0"
  }
}
```

- [ ] **Step 2: Create index.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Fitness Coach</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
```

- [ ] **Step 3: Create vite.config.js**

```javascript
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/images': 'http://127.0.0.1:8000',
    },
  },
});
```

- [ ] **Step 4: Create main.jsx**

```jsx
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
```

- [ ] **Step 5: Create placeholder App.jsx**

```jsx
export default function App() {
  return <div>Fitness Coach</div>;
}
```

- [ ] **Step 6: Install dependencies and verify dev server**

```bash
cd frontend
npm install
npx vite --host &
sleep 3
curl -s http://localhost:3000 | head -5
```

Expected: HTML page served

- [ ] **Step 7: Commit**

```bash
git add frontend/
git commit -m "feat: scaffold Vite + React frontend project"
```

---

### Task 7: Frontend - API Client

**Files:**
- Create: `frontend/src/api/client.js`

- [ ] **Step 1: Write API client**

创建 `frontend/src/api/client.js`：

```javascript
const BASE = '/api/v1';

export async function generatePlan(user, preferences) {
  const res = await fetch(`${BASE}/training-plan`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user, preferences }),
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export async function chatWithCoach(messages, currentPlan, userProfile) {
  const res = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, current_plan: currentPlan, user_profile: userProfile }),
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export async function checkHealth() {
  const res = await fetch(`${BASE}/health`);
  return res.json();
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/api/client.js
git commit -m "feat: add API client module"
```

---

### Task 8: Frontend - useChat Hook

**Files:**
- Create: `frontend/src/hooks/useChat.js`

- [ ] **Step 1: Write useChat hook**

创建 `frontend/src/hooks/useChat.js`：

```javascript
import { useReducer, useCallback } from 'react';

let nextId = 1;
function genId() { return String(nextId++); }

function reducer(state, action) {
  switch (action.type) {
    case 'ADD_MESSAGE':
      return { ...state, messages: [...state.messages, action.payload] };
    case 'SET_LOADING':
      return { ...state, isLoading: action.payload };
    case 'SET_ERROR':
      return { ...state, error: action.payload, isLoading: false };
    case 'CLEAR_ERROR':
      return { ...state, error: null };
    case 'SET_USER_PROFILE':
      return { ...state, userProfile: action.payload };
    case 'SET_CURRENT_PLAN':
      return { ...state, currentPlan: action.payload };
    case 'RESET':
      return initialState;
    default:
      return state;
  }
}

const initialForm = {
  id: 'form-0',
  role: 'bot',
  type: 'form',
  content: null,
  timestamp: Date.now(),
};

const initialState = {
  messages: [initialForm],
  isLoading: false,
  error: null,
  userProfile: null,
  currentPlan: null,
};

export function useChat() {
  const [state, dispatch] = useReducer(reducer, initialState);

  const addMessage = useCallback((msg) => {
    dispatch({ type: 'ADD_MESSAGE', payload: { ...msg, id: genId(), timestamp: Date.now() } });
  }, []);

  const submitProfile = useCallback(async (userProfile, preferences) => {
    const { generatePlan } = await import('../api/client.js');
    dispatch({ type: 'SET_USER_PROFILE', payload: userProfile });
    dispatch({ type: 'CLEAR_ERROR' });
    dispatch({ type: 'SET_LOADING', payload: true });

    try {
      const data = await generatePlan(userProfile, preferences);
      const plan = data.plan;
      const exercises = plan.weekly_schedule[0]?.exercises || [];
      const risk = plan.risk_assessment;

      const exercisesWithRisk = exercises.map((e) => {
        const score = risk.action_scores.find((s) => s.action === e.name);
        return {
          ...e,
          risk: score?.risk || 'safe',
          probability: score?.probability || 0,
          replaced: risk.replaced_actions.some((r) => r.original === e.name),
          replacement: risk.replaced_actions.find((r) => r.original === e.name)?.replacement || null,
        };
      });

      dispatch({ type: 'SET_CURRENT_PLAN', payload: plan });

      addMessage({
        role: 'bot',
        type: 'plan',
        content: {
          exercises: exercisesWithRisk,
          overallRisk: risk.overall_risk,
          replacedCount: risk.replaced_actions.length,
        },
      });
    } catch (err) {
      dispatch({ type: 'SET_ERROR', payload: err.message });
    } finally {
      dispatch({ type: 'SET_LOADING', payload: false });
    }
  }, [addMessage]);

  const sendMessage = useCallback(async (text) => {
    const { chatWithCoach } = await import('../api/client.js');
    dispatch({ type: 'CLEAR_ERROR' });
    addMessage({ role: 'user', type: 'text', content: text });
    dispatch({ type: 'SET_LOADING', payload: true });

    try {
      const history = state.messages
        .filter((m) => m.type === 'text')
        .map((m) => ({ role: m.role, content: m.content }));
      history.push({ role: 'user', content: text });

      const data = await chatWithCoach(history, state.currentPlan, state.userProfile);
      const plan = data.plan;
      const exercises = plan.weekly_schedule[0]?.exercises || [];
      const risk = plan.risk_assessment;

      const exercisesWithRisk = exercises.map((e) => {
        const score = risk.action_scores.find((s) => s.action === e.name);
        return {
          ...e,
          risk: score?.risk || 'safe',
          probability: score?.probability || 0,
          replaced: risk.replaced_actions.some((r) => r.original === e.name),
          replacement: risk.replaced_actions.find((r) => r.original === e.name)?.replacement || null,
        };
      });

      addMessage({
        role: 'bot',
        type: 'plan',
        content: {
          exercises: exercisesWithRisk,
          overallRisk: risk.overall_risk,
          replacedCount: risk.replaced_actions.length,
        },
      });
    } catch (err) {
      dispatch({ type: 'SET_ERROR', payload: err.message });
    } finally {
      dispatch({ type: 'SET_LOADING', payload: false });
    }
  }, [state.messages, state.currentPlan, state.userProfile, addMessage]);

  const reset = useCallback(() => {
    nextId = 1;
    dispatch({ type: 'RESET' });
  }, []);

  return { ...state, submitProfile, sendMessage, reset };
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/hooks/useChat.js
git commit -m "feat: add useChat hook with state management"
```

---

### Task 9: Frontend - ChatContainer + MessageBubble

**Files:**
- Create: `frontend/src/components/ChatContainer.jsx`
- Create: `frontend/src/components/ChatContainer.module.css`
- Create: `frontend/src/components/MessageBubble.jsx`
- Create: `frontend/src/components/MessageBubble.module.css`

- [ ] **Step 1: Write ChatContainer**

`ChatContainer.jsx`:
```jsx
import { useEffect, useRef } from 'react';
import MessageBubble from './MessageBubble';
import ChatInput from './ChatInput';
import RiskBadge from './RiskBadge';
import styles from './ChatContainer.module.css';

export default function ChatContainer({
  messages, isLoading, error, overallRisk,
  onSend, onSubmitProfile,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  return (
    <div className={styles.wrapper}>
      <header className={styles.header}>
        <span className={styles.logo}>Fitness Coach</span>
        {overallRisk && <RiskBadge level={overallRisk} />}
      </header>

      <div className={styles.messages}>
        {messages.map((msg) => (
          <MessageBubble key={msg.id} message={msg} onSubmitProfile={onSubmitProfile} />
        ))}
        {isLoading && (
          <div className={styles.loading}>
            <span className={styles.dot}>●</span>
            <span className={styles.dot}>●</span>
            <span className={styles.dot}>●</span>
          </div>
        )}
        {error && (
          <div className={styles.error}>
            Error: {error}
            <button onClick={() => window.location.reload()}>Retry</button>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <ChatInput onSend={onSend} disabled={isLoading} />
    </div>
  );
}
```

`ChatContainer.module.css`:
```css
.wrapper {
  max-width: 720px;
  margin: 0 auto;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: #0f172a;
  color: #e2e8f0;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 20px;
  border-bottom: 1px solid #1e293b;
  background: #1e293b;
}

.logo {
  font-size: 18px;
  font-weight: 600;
  color: #38bdf8;
}

.messages {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.loading {
  display: flex;
  gap: 6px;
  padding: 12px 16px;
}

.dot {
  color: #38bdf8;
  font-size: 10px;
  animation: pulse 1s infinite;
}
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }

@keyframes pulse {
  0%, 100% { opacity: 0.3; }
  50% { opacity: 1; }
}

.error {
  background: #7f1d1d;
  color: #fca5a5;
  padding: 10px 16px;
  border-radius: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.error button {
  background: #ef4444;
  border: none;
  color: white;
  padding: 4px 12px;
  border-radius: 4px;
  cursor: pointer;
}
```

- [ ] **Step 2: Write MessageBubble**

`MessageBubble.jsx`:
```jsx
import ProfileForm from './ProfileForm';
import PlanCard from './PlanCard';
import styles from './MessageBubble.module.css';

export default function MessageBubble({ message, onSubmitProfile }) {
  const { role, type, content } = message;

  if (type === 'form') {
    return (
      <div className={`${styles.bubble} ${styles.bot}`}>
        <p className={styles.greeting}>Hello! I'm your fitness coach. First, tell me about yourself.</p>
        <ProfileForm onSubmit={onSubmitProfile} />
      </div>
    );
  }

  if (type === 'plan') {
    return (
      <div className={`${styles.bubble} ${styles.bot}`}>
        <PlanCard data={content} />
      </div>
    );
  }

  if (type === 'loading') {
    return null;
  }

  return (
    <div className={`${styles.bubble} ${role === 'bot' ? styles.bot : styles.user}`}>
      {content}
    </div>
  );
}
```

`MessageBubble.module.css`:
```css
.bubble {
  max-width: 85%;
  padding: 12px 16px;
  border-radius: 12px;
  line-height: 1.5;
  word-break: break-word;
}

.bot {
  align-self: flex-start;
  background: #1e293b;
  border-radius: 12px 12px 12px 4px;
}

.user {
  align-self: flex-end;
  background: #1d4ed8;
  border-radius: 12px 12px 4px 12px;
  color: white;
}

.greeting {
  margin: 0 0 12px 0;
  font-size: 15px;
}
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/ChatContainer.jsx frontend/src/components/ChatContainer.module.css
git add frontend/src/components/MessageBubble.jsx frontend/src/components/MessageBubble.module.css
git commit -m "feat: add ChatContainer and MessageBubble components"
```

---

### Task 10: Frontend - ProfileForm

**Files:**
- Create: `frontend/src/components/ProfileForm.jsx`
- Create: `frontend/src/components/ProfileForm.module.css`

- [ ] **Step 1: Write ProfileForm component**

`ProfileForm.jsx`:
```jsx
import { useState } from 'react';
import styles from './ProfileForm.module.css';

const GOALS = ['general fitness', 'build muscle', 'lose weight', 'rehabilitation', 'endurance'];
const LEVELS = ['beginner', 'intermediate', 'advanced'];
const INJURIES = ['lower_back', 'knee', 'shoulder', 'neck', 'wrist', 'ankle', 'hip', 'elbow'];
const EQUIPMENT = ['body only', 'dumbbell', 'barbell', 'bands', 'kettlebells', 'machine', 'cable'];

export default function ProfileForm({ onSubmit }) {
  const [form, setForm] = useState({
    age: 30, weight: 75, height: 175,
    injury_history: [], goal: 'general fitness',
    equipment: ['body only'], experience_level: 'beginner',
  });
  const [errors, setErrors] = useState({});

  const set = (key, val) => setForm(f => ({ ...f, [key]: val }));

  const toggleArray = (arr, item) =>
    arr.includes(item) ? arr.filter(i => i !== item) : [...arr, item];

  const validate = () => {
    const e = {};
    if (form.age < 10 || form.age > 100) e.age = 'Age 10-100';
    if (form.weight < 30 || form.weight > 300) e.weight = 'Weight 30-300 kg';
    if (form.height < 100 || form.height > 250) e.height = 'Height 100-250 cm';
    setErrors(e);
    return Object.keys(e).length === 0;
  };

  const handleSubmit = () => {
    if (validate()) {
      onSubmit(form, { duration_weeks: 4, sessions_per_week: 3 });
    }
  };

  const fieldClass = (key) => `${styles.field} ${errors[key] ? styles.fieldError : ''}`;

  return (
    <div className={styles.card}>
      <div className={styles.row}>
        <div className={fieldClass('age')}>
          <label>Age</label>
          <input type="number" value={form.age}
            onChange={e => set('age', Number(e.target.value))} />
          {errors.age && <span className={styles.err}>{errors.age}</span>}
        </div>
        <div className={fieldClass('weight')}>
          <label>Weight (kg)</label>
          <input type="number" value={form.weight}
            onChange={e => set('weight', Number(e.target.value))} />
          {errors.weight && <span className={styles.err}>{errors.weight}</span>}
        </div>
        <div className={fieldClass('height')}>
          <label>Height (cm)</label>
          <input type="number" value={form.height}
            onChange={e => set('height', Number(e.target.value))} />
          {errors.height && <span className={styles.err}>{errors.height}</span>}
        </div>
      </div>

      <div className={styles.field}>
        <label>Goal</label>
        <select value={form.goal} onChange={e => set('goal', e.target.value)}>
          {GOALS.map(g => <option key={g} value={g}>{g}</option>)}
        </select>
      </div>

      <div className={styles.field}>
        <label>Experience</label>
        <div className={styles.chips}>
          {LEVELS.map(l => (
            <button key={l} type="button"
              className={`${styles.chip} ${form.experience_level === l ? styles.chipActive : ''}`}
              onClick={() => set('experience_level', l)}>{l}</button>
          ))}
        </div>
      </div>

      <div className={styles.field}>
        <label>Injury History</label>
        <div className={styles.chips}>
          {INJURIES.map(i => (
            <button key={i} type="button"
              className={`${styles.chip} ${form.injury_history.includes(i) ? styles.chipActiveInjury : ''}`}
              onClick={() => set('injury_history', toggleArray([...form.injury_history], i))}>
              {i.replace('_', ' ')}
            </button>
          ))}
        </div>
      </div>

      <div className={styles.field}>
        <label>Equipment</label>
        <div className={styles.chips}>
          {EQUIPMENT.map(eq => (
            <button key={eq} type="button"
              className={`${styles.chip} ${form.equipment.includes(eq) ? styles.chipActive : ''}`}
              onClick={() => set('equipment', toggleArray([...form.equipment], eq))}>
              {eq}
            </button>
          ))}
        </div>
      </div>

      <button className={styles.submit} onClick={handleSubmit}>
        Generate Plan
      </button>
    </div>
  );
}
```

`ProfileForm.module.css`:
```css
.card {
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.row {
  display: flex;
  gap: 10px;
}

.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}

.field label {
  font-size: 12px;
  color: #94a3b8;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.field input, .field select {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 6px;
  padding: 8px 10px;
  color: #e2e8f0;
  font-size: 14px;
}

.field input:focus, .field select:focus {
  outline: none;
  border-color: #38bdf8;
}

.fieldError input {
  border-color: #ef4444;
}

.err {
  font-size: 11px;
  color: #ef4444;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.chip {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 16px;
  padding: 4px 12px;
  font-size: 12px;
  color: #94a3b8;
  cursor: pointer;
  transition: all 0.15s;
}

.chip:hover {
  border-color: #38bdf8;
  color: #e2e8f0;
}

.chipActive {
  background: #1d4ed8;
  border-color: #1d4ed8;
  color: white;
}

.chipActiveInjury {
  background: #b91c1c;
  border-color: #b91c1c;
  color: white;
}

.submit {
  background: linear-gradient(135deg, #1d4ed8, #7c3aed);
  border: none;
  border-radius: 8px;
  padding: 12px;
  color: white;
  font-size: 15px;
  font-weight: 600;
  cursor: pointer;
  transition: opacity 0.2s;
}

.submit:hover {
  opacity: 0.9;
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/components/ProfileForm.jsx frontend/src/components/ProfileForm.module.css
git commit -m "feat: add ProfileForm component with validation"
```

---

### Task 11: Frontend - RiskBadge + ExerciseItem

**Files:**
- Create: `frontend/src/components/RiskBadge.jsx`
- Create: `frontend/src/components/RiskBadge.module.css`
- Create: `frontend/src/components/ExerciseItem.jsx`
- Create: `frontend/src/components/ExerciseItem.module.css`

- [ ] **Step 1: Write RiskBadge**

`RiskBadge.jsx`:
```jsx
import styles from './RiskBadge.module.css';

const LABELS = { safe: 'SAFE', caution: 'CAUTION', high: 'HIGH' };

export default function RiskBadge({ level }) {
  return (
    <span className={`${styles.badge} ${styles[level]}`}>
      {LABELS[level] || level}
    </span>
  );
}
```

`RiskBadge.module.css`:
```css
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.5px;
}

.safe {
  background: #166534;
  color: #4ade80;
}

.caution {
  background: #713f12;
  color: #facc15;
}

.high {
  background: #7f1d1d;
  color: #f87171;
}
```

- [ ] **Step 2: Write ExerciseItem**

`ExerciseItem.jsx`:
```jsx
import RiskBadge from './RiskBadge';
import styles from './ExerciseItem.module.css';

export default function ExerciseItem({ exercise }) {
  const { name, sets, reps, notes, risk, replaced, replacement, images } = exercise;

  return (
    <div className={`${styles.item} ${styles[risk]} ${replaced ? styles.replaced : ''}`}>
      {images && images[0] && (
        <img className={styles.thumb} src={images[0]} alt={name} />
      )}
      <div className={styles.info}>
        <div className={styles.topRow}>
          <span className={`${styles.name} ${replaced ? styles.strikethrough : ''}`}>
            {name}
          </span>
          <RiskBadge level={risk} />
        </div>
        <div className={styles.meta}>
          {sets} sets × {reps}
          {replacement && (
            <span className={styles.replacement}>→ {replacement}</span>
          )}
        </div>
        {notes && <div className={styles.notes}>{notes}</div>}
      </div>
    </div>
  );
}
```

`ExerciseItem.module.css`:
```css
.item {
  display: flex;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  background: #0f172a;
  border-left: 4px solid transparent;
}

.safe { border-left-color: #22c55e; }
.caution { border-left-color: #eab308; }
.high { border-left-color: #ef4444; }

.replaced {
  opacity: 0.6;
}

.thumb {
  width: 48px;
  height: 48px;
  border-radius: 6px;
  object-fit: cover;
  background: #1e293b;
}

.info {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.topRow {
  display: flex;
  align-items: center;
  gap: 8px;
}

.name {
  font-size: 14px;
  font-weight: 500;
}

.strikethrough {
  text-decoration: line-through;
  color: #94a3b8;
}

.meta {
  font-size: 13px;
  color: #94a3b8;
}

.replacement {
  color: #4ade80;
  margin-left: 6px;
  font-size: 12px;
}

.notes {
  font-size: 12px;
  color: #64748b;
  margin-top: 2px;
}
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/RiskBadge.jsx frontend/src/components/RiskBadge.module.css
git add frontend/src/components/ExerciseItem.jsx frontend/src/components/ExerciseItem.module.css
git commit -m "feat: add RiskBadge and ExerciseItem components"
```

---

### Task 12: Frontend - PlanCard

**Files:**
- Create: `frontend/src/components/PlanCard.jsx`
- Create: `frontend/src/components/PlanCard.module.css`

- [ ] **Step 1: Write PlanCard**

`PlanCard.jsx`:
```jsx
import ExerciseItem from './ExerciseItem';
import RiskBadge from './RiskBadge';
import styles from './PlanCard.module.css';

export default function PlanCard({ data }) {
  const { exercises, overallRisk, replacedCount } = data;

  return (
    <div className={styles.card}>
      <div className={styles.header}>
        <span className={styles.title}>Training Plan</span>
        <div className={styles.headerBadges}>
          <span className={styles.session}>Session 1</span>
          <RiskBadge level={overallRisk} />
        </div>
      </div>

      {replacedCount > 0 && (
        <div className={styles.replacedNotice}>
          {replacedCount} high-risk exercise{replacedCount > 1 ? 's' : ''} replaced
        </div>
      )}

      <div className={styles.exerciseList}>
        {exercises.map((ex, i) => (
          <ExerciseItem key={i} exercise={ex} />
        ))}
      </div>

      <div className={styles.footer}>
        {exercises.length} exercises · overall risk: {overallRisk}
      </div>
    </div>
  );
}
```

`PlanCard.module.css`:
```css
.card {
  background: #1e293b;
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid #334155;
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 12px 16px;
  border-bottom: 1px solid #334155;
}

.title {
  font-size: 15px;
  font-weight: 600;
}

.headerBadges {
  display: flex;
  align-items: center;
  gap: 8px;
}

.session {
  font-size: 12px;
  color: #94a3b8;
}

.replacedNotice {
  padding: 8px 16px;
  background: #713f12;
  color: #facc15;
  font-size: 13px;
  font-weight: 500;
}

.exerciseList {
  display: flex;
  flex-direction: column;
  gap: 1px;
  background: #334155;
}

.footer {
  padding: 8px 16px;
  font-size: 12px;
  color: #64748b;
  text-align: center;
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/components/PlanCard.jsx frontend/src/components/PlanCard.module.css
git commit -m "feat: add PlanCard component"
```

---

### Task 13: Frontend - ChatInput + App Assembly

**Files:**
- Create: `frontend/src/components/ChatInput.jsx`
- Create: `frontend/src/components/ChatInput.module.css`
- Modify: `frontend/src/App.jsx`
- Create: `frontend/src/App.module.css`

- [ ] **Step 1: Write ChatInput**

`ChatInput.jsx`:
```jsx
import { useState } from 'react';
import styles from './ChatInput.module.css';

export default function ChatInput({ onSend, disabled }) {
  const [text, setText] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (text.trim() && !disabled) {
      onSend(text.trim());
      setText('');
    }
  };

  return (
    <form className={styles.form} onSubmit={handleSubmit}>
      <input
        className={styles.input}
        type="text"
        value={text}
        onChange={e => setText(e.target.value)}
        placeholder={disabled ? 'Generating...' : 'Adjust your plan (e.g. "replace squats")...'}
        disabled={disabled}
      />
      <button className={styles.btn} type="submit" disabled={disabled}>Send</button>
    </form>
  );
}
```

`ChatInput.module.css`:
```css
.form {
  display: flex;
  gap: 8px;
  padding: 12px 16px;
  border-top: 1px solid #1e293b;
  background: #1e293b;
}

.input {
  flex: 1;
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 10px 14px;
  color: #e2e8f0;
  font-size: 14px;
}

.input:focus {
  outline: none;
  border-color: #38bdf8;
}

.input::placeholder {
  color: #64748b;
}

.btn {
  background: #1d4ed8;
  border: none;
  border-radius: 8px;
  padding: 10px 20px;
  color: white;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  transition: opacity 0.2s;
}

.btn:hover {
  opacity: 0.9;
}

.btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
```

- [ ] **Step 2: Write App.jsx (assembly)**

`App.jsx`:
```jsx
import { useChat } from './hooks/useChat';
import ChatContainer from './components/ChatContainer';
import styles from './App.module.css';

export default function App() {
  const {
    messages, isLoading, error, currentPlan,
    submitProfile, sendMessage, reset,
  } = useChat();

  const risk = currentPlan?.risk_assessment;
  const overallRisk = risk?.overall_risk;

  const handleSubmitProfile = (user, prefs) => {
    submitProfile(user, prefs);
  };

  return (
    <div className={styles.app}>
      <ChatContainer
        messages={messages}
        isLoading={isLoading}
        error={error}
        overallRisk={overallRisk}
        onSend={sendMessage}
        onSubmitProfile={handleSubmitProfile}
      />
      {currentPlan && (
        <button className={styles.resetBtn} onClick={reset}>
          Start Over
        </button>
      )}
    </div>
  );
}
```

`App.module.css`:
```css
.app {
  position: relative;
}

.resetBtn {
  position: fixed;
  top: 12px;
  right: 20px;
  z-index: 10;
  background: transparent;
  border: 1px solid #334155;
  color: #94a3b8;
  padding: 4px 12px;
  border-radius: 6px;
  font-size: 12px;
  cursor: pointer;
}

.resetBtn:hover {
  color: #e2e8f0;
  border-color: #64748b;
}
```

- [ ] **Step 3: Verify frontend builds**

```bash
cd frontend
npx vite build
```

Expected: Build succeeds, no errors in `frontend/dist/`

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/ChatInput.jsx frontend/src/components/ChatInput.module.css
git add frontend/src/App.jsx frontend/src/App.module.css
git commit -m "feat: add ChatInput and assemble App"
```

---

### Task 14: Frontend - Static File Serving + Integration

**Files:**
- Modify: `src/api/main.py`

- [ ] **Step 1: Serve frontend static files in production**

在 `src/api/main.py` 的 `app.mount("/images", ...)` 之后追加：

```python
import os as _os
_frontend_dist = _os.path.join(_os.path.dirname(__file__), "../../frontend/dist")
if _os.path.exists(_frontend_dist):
    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
```

- [ ] **Step 2: Verify integration end-to-end**

```bash
cd frontend
npx vite build
cd ..
export DEEPSEEK_API_KEY="your-deepseek-api-key-here"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
sleep 4
curl -s http://localhost:8000/ | grep "root"
```

Expected: Returns `index.html` content with `<div id="root">`

- [ ] **Step 3: Kill server and commit**

```bash
taskkill /F /IM python.exe
git add src/api/main.py
git commit -m "feat: serve frontend static files from FastAPI"
```

---

### Task 15: E2E Verification + Final Tests

- [ ] **Step 1: Run full test suite**

```bash
cd fitness-coach
export DEEPSEEK_API_KEY="your-deepseek-api-key-here"
python -m pytest tests/ -v
```

Expected: 61 passed

- [ ] **Step 2: Build and start full app**

```bash
cd frontend && npx vite build && cd ..
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- [ ] **Step 3: Manual E2E check**

Open `http://localhost:8000` in browser. Verify:
1. Welcome message + form card displayed
2. Fill form → click "Generate Plan" → plan card appears with color-coded exercises
3. Type "remove pushups" → exercise removed from plan
4. Click "Start Over" → returns to welcome form

- [ ] **Step 4: Commit**

```bash
git add .
git commit -m "chore: E2E verification passed"
```

---

## 执行建议

推荐使用 **subagent-driven-development**，每个 Task 派一个子代理实现 + review。
