from sakt_core.utils import set_logging
from config.service_config import API_HOST, API_PORT, API_RELOAD
import logging
import uvicorn

logger, _ = set_logging("sakt_service", "api")


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("🚀 SAKT Service starting")
    logger.info(f"🌐 API endpoint: http://{API_HOST}:{API_PORT}")
    logger.info(f"📖 API docs: http://{API_HOST}:{API_PORT}/docs")
    logger.info("=" * 60)

    # FastAPI execution
    try:
        logger.info(f"🚀 Starting server: {API_HOST}:{API_PORT}")
        
        uvicorn.run(
            "api.rest:app",
            host=API_HOST,
            port=API_PORT,
            reload=API_RELOAD,
            log_config={
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {
                    "default": {
                        "format": "[%(asctime)s] %(levelname)-8s - %(message)s",
                    },
                },
            }
        )
    except Exception as e:
        logger.error(f"❌ Server startup error: {str(e)}", exc_info=True)
        raise
