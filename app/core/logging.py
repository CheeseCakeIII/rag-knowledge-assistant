from loguru import logger
import os
import sys
from app.core.config import settings

def configure_logging() -> None:
    logger.remove()
    level = settings.log_level.upper()
    logger.add(sys.stdout, level=level, backtrace=False, diagnose=False)
    # Reduce noisy logs
    os.environ.setdefault("UVICORN_LOG_LEVEL", level.lower())
