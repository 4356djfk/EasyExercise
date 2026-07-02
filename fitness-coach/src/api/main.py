import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routes import router

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from orchestrator.pipeline import Orchestrator
    from orchestrator.action_registry import ActionRegistry
    from orchestrator.agent import FitnessAgent
    from classifier.inference import RiskInference
    from llm.deepseek_client import DeepSeekClient
    from knowledge.store import KnowledgeStore

    app.state.registry = ActionRegistry(data_dir="data")
    app.state.inference = RiskInference(model_path="models/classifier.pt")
    app.state.llm = DeepSeekClient()
    app.state.knowledge = KnowledgeStore()
    app.state.orchestrator = Orchestrator(
        app.state.registry, app.state.inference, app.state.llm
    )
    app.state.agent = FitnessAgent(
        llm_client=app.state.llm,
        registry=app.state.registry,
        inference=app.state.inference,
        safety_filter=app.state.orchestrator.safety_filter,
        knowledge_store=app.state.knowledge,
    )
    logging.info("Models loaded, ready to serve.")
    yield


app = FastAPI(title="Fitness Coach Agent", version="0.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

app.mount("/images", StaticFiles(directory="data/exercises"), name="images")

import os as _os
_frontend_dist = _os.path.join(_os.path.dirname(__file__), "../../frontend/dist")
if _os.path.exists(_frontend_dist):
    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
