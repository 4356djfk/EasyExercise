from typing import Optional
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    age: int = Field(ge=10, le=100)
    weight: float = Field(ge=30, le=300)
    height: float = Field(ge=100, le=250)
    injury_history: list[str] = Field(default_factory=list)
    goal: str
    equipment: list[str] = Field(default_factory=list)
    experience_level: str = Field(default="beginner")


class TrainingPreferences(BaseModel):
    duration_weeks: int = Field(default=4, ge=1, le=52)
    sessions_per_week: int = Field(default=3, ge=1, le=7)


class TrainingPlanRequest(BaseModel):
    user: UserProfile
    preferences: TrainingPreferences = Field(default_factory=TrainingPreferences)


class ActionScore(BaseModel):
    action: str
    risk: str
    probability: float
    images: list[str] = Field(default_factory=list)


class ReplacedAction(BaseModel):
    original: str
    original_id: str
    risk_level: str
    probability: float
    replacement: Optional[str] = None
    reason: str


class RiskAssessment(BaseModel):
    overall_risk: str
    action_scores: list[ActionScore]
    replaced_actions: list[ReplacedAction]


class Session(BaseModel):
    session: int
    focus: str = ""
    exercises: list[dict]


class Plan(BaseModel):
    weekly_schedule: list[Session]
    risk_assessment: RiskAssessment


class TrainingPlanResponse(BaseModel):
    plan: Plan
    message: str = ""


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    current_plan: Optional[dict] = None
    user_profile: Optional[UserProfile] = None


class SuggestedExercise(BaseModel):
    name: str
    images: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    message: str
    plan: dict
    modified: bool = False
    suggestions: list[SuggestedExercise] = Field(default_factory=list)


class AgentPlanResponse(BaseModel):
    plan: Plan
    message: str = ""
    turns: int = 0
    mode: str = "agent"


class AgentChatResponse(BaseModel):
    message: str
    plan: dict
    modified: bool = False
    suggestions: list[SuggestedExercise] = Field(default_factory=list)
    turns: int = 0
    mode: str = "agent"
