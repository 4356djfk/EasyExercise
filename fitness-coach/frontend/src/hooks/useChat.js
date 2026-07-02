import { useReducer, useCallback, useEffect, useRef } from 'react';

const STORAGE_KEY = 'fitness-coach-chat';

let nextId = 1;
function genId() { return String(nextId++); }

function freshInitialState() {
  return {
    messages: [{
      id: 'form-0',
      role: 'assistant',
      type: 'form',
      content: null,
      timestamp: Date.now(),
    }],
    isLoading: false,
    error: null,
    userProfile: null,
    currentPlan: null,
  };
}

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const saved = JSON.parse(raw);
    if (saved.messages?.length) {
      nextId = Math.max(...saved.messages.map((m) => Number(m.id) || 0), 0) + 1;
      return {
        ...freshInitialState(),
        messages: saved.messages,
        userProfile: saved.userProfile || null,
        currentPlan: saved.currentPlan || null,
      };
    }
  } catch { /* corrupted data, start fresh */ }
  return null;
}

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
      return freshInitialState();
    default:
      return state;
  }
}

function enrichExercises(plan) {
  const schedule = plan.weekly_schedule || [];
  const risk = plan.risk_assessment;

  return {
    sessions: schedule.map((session) => ({
      session: session.session,
      focus: session.focus || '',
      exercises: (session.exercises || []).map((e) => {
        const score = risk.action_scores.find((s) => s.action === e.name);
        return {
          ...e,
          risk: score?.risk || 'safe',
          probability: score?.probability || 0,
          replaced: risk.replaced_actions.some((r) => r.original === e.name),
          replacement: risk.replaced_actions.find((r) => r.original === e.name)?.replacement || null,
        };
      }),
    })),
    totalExercises: schedule.reduce((sum, s) => sum + (s.exercises || []).length, 0),
  };
}

export function useChat() {
  const [state, dispatch] = useReducer(reducer, null, () => loadState() || freshInitialState());
  const didRestore = useRef(!!loadState());

  // Persist to localStorage when durable state changes
  useEffect(() => {
    const toSave = {
      messages: state.messages,
      userProfile: state.userProfile,
      currentPlan: state.currentPlan,
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(toSave));
  }, [state.messages, state.userProfile, state.currentPlan]);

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
      const risk = plan.risk_assessment;
      const enriched = enrichExercises(plan);

      dispatch({ type: 'SET_CURRENT_PLAN', payload: plan });

      const replacedCount = risk.replaced_actions.length;
      let intro = data.message;
      if (!intro) {
        intro = '好的，已根据你的身体状况生成训练计划 👇';
        if (replacedCount > 0) {
          intro += ` 系统自动替换了 ${replacedCount} 个高风险动作，已用绿色标注替代方案。`;
        } else {
          intro += ' 所有动作风险等级均为安全。你可以通过下方输入框随时调整，比如"把深蹲换掉"。';
        }
      }

      addMessage({ role: 'assistant', type: 'text', content: intro });
      addMessage({
        role: 'assistant',
        type: 'plan',
        content: {
          sessions: enriched.sessions,
          totalExercises: enriched.totalExercises,
          overallRisk: risk.overall_risk,
          replacedCount,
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
      const hasValidPlan = plan && plan.risk_assessment && plan.weekly_schedule;
      const suggestions = data.suggestions || [];

      addMessage({ role: 'assistant', type: 'text', content: data.message || '收到！还需要调整什么吗？' });

      if (suggestions.length > 0) {
        addMessage({ role: 'assistant', type: 'suggestions', content: suggestions });
      }

      if (hasValidPlan && data.modified) {
        const risk = plan.risk_assessment;
        const enriched = enrichExercises(plan);
        addMessage({
          role: 'assistant',
          type: 'plan',
          content: {
            sessions: enriched.sessions,
            totalExercises: enriched.totalExercises,
            overallRisk: risk.overall_risk,
            replacedCount: risk.replaced_actions.length,
          },
        });
      }
    } catch (err) {
      dispatch({ type: 'SET_ERROR', payload: err.message });
    } finally {
      dispatch({ type: 'SET_LOADING', payload: false });
    }
  }, [state.messages, state.currentPlan, state.userProfile, addMessage]);

  const reset = useCallback(() => {
    nextId = 1;
    localStorage.removeItem(STORAGE_KEY);
    dispatch({ type: 'RESET' });
  }, []);

  return { ...state, submitProfile, sendMessage, reset };
}
