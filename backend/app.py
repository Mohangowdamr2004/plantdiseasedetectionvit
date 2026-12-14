"""
app.py -- Plantify REST API (Flask application factory).

Run from the project root:
    .venv-1\\Scripts\\python.exe -m backend.app        (or simply START_PLANTIFY.bat, which also starts the frontend)
Environment variables are documented in backend/config.py.
"""

import logging
import os
from pathlib import Path

from flask import Flask
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from backend.config import Config, resolve_secret_key
from backend.routes import ai_routes, analysis_routes, chatbot_routes, disease_info_routes, disease_routes, history_routes, model_routes, quality_routes, reference_routes
from backend.services.analysis_service import AnalysisService
from backend.services.assistant_service import AssistantService, GeneralModel
from backend.services.care_knowledge import CareKnowledge
from backend.services.chatbot_service import ChatbotService
from backend.services.comparison_service import ComparisonService, ReferenceService
from backend.services.disease_links import DiseaseLinks
from backend.services.feedback_service import FeedbackService
from backend.services.guidance_service import GuidanceService
from backend.services.history_service import HistoryService
from backend.services.knowledge_base import KnowledgeBase
from backend.services.llm_assistant import LLMAssistant
from backend.services.llm_service import LLMEngine, LLMSettings
from backend.services.vision_chat import VisionChat
from backend.services.vision_service import VisionService
from backend.services.model_registry import GpuMemoryExhausted, ModelRegistry
from backend.services.prediction_service import PredictionService
from backend.services.quality_service import QualityAdvisor
from backend.services.recommendation_service import RecommendationService
from backend.services.validation_service import ValidationService
from backend.utils.responses import error
from backend.utils.warmup import preload_ml_imports


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)
    if overrides and "MAX_UPLOAD_MB" in overrides and "MAX_CONTENT_LENGTH" not in overrides:
        app.config["MAX_CONTENT_LENGTH"] = overrides["MAX_UPLOAD_MB"] * 1024 * 1024
    app.config["SECRET_KEY"] = resolve_secret_key(app.config.get("SECRET_KEY"), app.config.get("ENV"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # import lazily-loaded ML libraries once, single-threaded (a first-import race in parallel requests caused HTTP 500 on /api/disease/analyze)
    if app.config.get("PRELOAD_ML_IMPORTS", True):
        preload_ml_imports()

    CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}}, supports_credentials=True,
         allow_headers=["Content-Type", "X-Client-Id", "X-CSRF-Token"], methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])

    kb = KnowledgeBase(app.config["KNOWLEDGE_BASE_DIR"])
    recommender = RecommendationService(app.config["DISEASE_DESCRIPTIONS_FILE"], kb)
    registry = ModelRegistry(app.config)
    references = ReferenceService(app.config["REFERENCE_DIR"])
    comparison = ComparisonService(kb, references)
    guidance = GuidanceService(kb, app.config["PROJECT_ROOT"])
    validator = ValidationService(app.config["VALIDATION_DIR"], app.config["PROJECT_ROOT"], device=registry.device,
                                  enabled=app.config["VALIDATION_ENABLED"])
    intent_model = None
    if app.config["INTENT_MODEL_FILE"] and Path(app.config["INTENT_MODEL_FILE"]).is_file():
        try:
            from ml.chatbot.intent_model import IntentModel
            intent_model = IntentModel.load(app.config["INTENT_MODEL_FILE"])
        except Exception:  # noqa: BLE001 - the assistant still works with keyword routing
            app.logger.exception("could not load the GRU intent model; using keyword routing only")
    predictor = PredictionService(registry, recommender, app.config, comparison, validator, guidance)
    analysis = AnalysisService(registry, predictor, validator, kb, guidance, recommender, app.config["PROJECT_ROOT"], app.config["RAG_STORE_DIR"], app.config["ANALYSIS_CONFIG_FILE"])
    chatbot = ChatbotService(kb, intent_model, guidance)
    care = CareKnowledge()
    llm_settings = LLMSettings.from_env()
    if llm_settings.problem:
        app.logger.warning("AI assistant layer is OFF: %s", llm_settings.problem)
    llm_engine = LLMEngine.from_settings(llm_settings)      # None unless the operator configured a provider + key (PLANTIFY_LLM_*) and left the text chatbot AI on: no external model is called by default
    vision = VisionService.from_env(os.environ, llm_settings)      # the photo analysis: its OWN switch (PLANTIFY_VISION_ENABLED), its OWN model, off by default
    llm_assistant = LLMAssistant(llm_engine) if llm_engine else None
    general_model = None if llm_engine else GeneralModel.from_env()       # the older single-question hook; superseded by the LLM layer whenever that is configured
    feedback = FeedbackService(app.config["FEEDBACK_DB"], app.config["FEEDBACK_IMAGES_DIR"], registry.reference_classes)
    app.extensions["plantify"] = {
        "kb": kb, "registry": registry, "recommender": recommender,
        "predictor": predictor, "analysis": analysis, "feedback": feedback,
        "validator": validator, "guidance": guidance,
        "quality": QualityAdvisor(validator.config, Path(app.config["VALIDATION_DIR"]) / "quality_advisory_v6.json"),
        "references": references, "comparison": comparison,
        "chatbot": chatbot, "intent_model": intent_model, "care": care, "general_model": general_model,
        "assistant": AssistantService(chatbot, care, general_model, kb, llm_assistant), "llm_assistant": llm_assistant, "vision": vision,
        "history": HistoryService(app.config["HISTORY_DB"], app.config["HISTORY_MAX_ROWS_PER_CLIENT"]),
        "disease_links": DiseaseLinks(Path(app.config["PROJECT_ROOT"]) / "backend" / "disease_links.json"),
    }

    from backend.auth import init_auth
    init_auth(app, crops_provider=lambda: [c["crop"] for c in guidance.supported_crops()],
              extra_cleanup=lambda uid: (feedback.delete_for_client(f"user-{uid}"), vision.images.purge_user(uid)))
    vision.bind(app.extensions["plantify_auth"].db)
    app.extensions["plantify"]["vision_chat"] = VisionChat(vision, llm_settings, llm_settings.share_user_data) if vision.enabled else None

    for module in (model_routes, disease_routes, chatbot_routes, history_routes, reference_routes, analysis_routes, quality_routes, disease_info_routes, ai_routes):
        app.register_blueprint(module.bp)

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error("file_too_large", f"The upload exceeds the {app.config['MAX_UPLOAD_MB']} MB limit.", 413)

    @app.errorhandler(GpuMemoryExhausted)
    def gpu_exhausted(exc):
        app.logger.error("GPU memory exhausted: %s", exc)
        return error("gpu_memory_exhausted", "The server's GPU is temporarily out of memory. Please retry in a moment.", 503)

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return error(exc.name.lower().replace(" ", "_"), exc.description, exc.code)

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("unhandled error")
        return error("internal_error", "An unexpected server error occurred.", 500)

    return app


def main():
    app = create_app()
    # Debug mode is never enabled implicitly; the Werkzeug debugger allows code execution.
    app.run(host=app.config["HOST"], port=app.config["PORT"], debug=app.config["DEBUG"], threaded=True)


if __name__ == "__main__":
    main()
