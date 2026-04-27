"""
Logging configuration for the MCNP5 RAG agent.
"""
import sys
from pathlib import Path

from loguru import logger

from .config import settings


# Remove default handler
logger.remove()

# Console handler with color
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True,
)

# File handler
log_file = settings.logs_dir / "mcnp5_rag_agent.log"
logger.add(
    log_file,
    rotation="10 MB",
    retention="30 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG",
    compression="zip",
)

__all__ = ["logger"]