"""
warmup.py -- import every lazily-imported ML dependency once, in the main thread, before the threaded server accepts requests.

Why: `transformers` exposes its classes through a lazy module. If the first access happens in two request threads at the same time
(for example a Compare page that fires several predictions at once), one thread can see a half-initialised module and fail with
``ImportError: cannot import name 'AutoModel' from 'transformers'``. That error used to surface as HTTP 500 from POST /api/disease/analyze
(reproduced 2026-11-15 with 12 parallel requests against the real server). Importing here removes the race; nothing is loaded onto a device.
"""

import logging

logger = logging.getLogger(__name__)


def preload_ml_imports():
    """Returns the list of modules that could not be imported (empty on a healthy install)."""
    failed = []
    for stmt in (
        "from transformers import AutoModel, AutoTokenizer, AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor",
        "import torchvision.transforms, torchvision.models",
        "from scipy.special import softmax, logsumexp",
        "import sklearn.metrics, sklearn.linear_model",
        "from qdrant_client import QdrantClient, models",
        "import ml.vit.vit_model, ml.common.checkpoint, ml.ood.plant_presence, ml.rag.text_embedder, ml.rag.vector_store",
    ):
        try:
            exec(stmt, {})  # noqa: S102 - fixed, trusted import statements above
        except Exception:  # noqa: BLE001 - reported, the feature that needs it will report its own error
            logger.exception("preload failed: %s", stmt)
            failed.append(stmt)
    return failed
