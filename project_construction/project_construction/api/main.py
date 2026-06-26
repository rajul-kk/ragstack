from shared.api_base import create_app

from .routes import router

app = create_app("Construction Compliance Agent")
app.include_router(router)
