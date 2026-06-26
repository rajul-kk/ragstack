from shared.api_base import create_app

from .routes import router

app = create_app("Financial Reasoning Agent")
app.include_router(router)
