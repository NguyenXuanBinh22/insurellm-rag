import os
import uvicorn


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload_enabled = os.getenv("RELOAD", "false").lower() in ("1", "true", "yes")

    print(f"Starting Insurellm RAG API on http://localhost:{port}")
    print(f"Swagger UI available at    http://localhost:{port}/docs")
    uvicorn.run("api.app:app", host=host, port=port, reload=reload_enabled)
