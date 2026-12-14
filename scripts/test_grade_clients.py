import asyncio
from collections import deque
from types import SimpleNamespace

import pytest
from aiohttp import web

from src import bot
from web import app as web_app


def test_grade_retry_after_ignores_hits_outside_the_blocking_window(monkeypatch):
    monkeypatch.setattr(web_app.time, "time", lambda: 1_000)
    monkeypatch.setattr(web_app, "_rl_last_sweep", [1_000])
    monkeypatch.setattr(web_app, "_rl_hits", {
        ("local", "grade"): deque([800, 970.2, 972, 974, 976, 978, 980]),
    })
    request = SimpleNamespace(
        url=SimpleNamespace(path="/api/grade"), headers={}, client=SimpleNamespace(host="local"),
    )
    response = asyncio.run(web_app._rate_limit(request, None))
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "31"


@pytest.mark.parametrize("status", [413, 429, 503])
def test_discord_client_preserves_expected_grading_errors(monkeypatch, status):
    payload = {"ok": False, "message": f"Grader returned {status}"}

    async def check():
        async def grade(request):
            form = await request.post()
            assert form["source"] == "bot"
            return web.json_response(payload, status=status)

        app = web.Application()
        app.router.add_post("/api/grade", grade)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            monkeypatch.setattr(bot.config, "WEB_BASE_URL", f"http://127.0.0.1:{port}")
            assert await bot._grade_via_api(b"photo") == payload
        finally:
            await runner.cleanup()

    asyncio.run(check())
