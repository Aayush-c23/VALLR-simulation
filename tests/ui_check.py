"""Optional headless browser UI check (requires Playwright + Chrome/Edge).

Run with a system Python that has playwright installed:
  1) start server:  .venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  2) run check:     python tests\\ui_check.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "temp" / "ui_shots"
OUT.mkdir(parents=True, exist_ok=True)
BASE = os.getenv("VALLR_UI_BASE", "http://127.0.0.1:8000")

try:
    from playwright.sync_api import sync_playwright
except Exception as exc:  # pragma: no cover
    print(f"SKIP: playwright not installed ({exc})")
    sys.exit(0)


def main() -> int:
    errors: list[str] = []
    console_errors: list[str] = []
    with sync_playwright() as p:
        browser = None
        launch_attempts = [
            {"channel": "chrome"},
            {"channel": "msedge"},
            {"executable_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe"},
            {"executable_path": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"},
        ]
        for kwargs in launch_attempts:
            try:
                browser = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if browser is None:
            print("SKIP: no Chromium-based browser available")
            return 0

        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(f"console.{msg.type}: {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("requestfailed", lambda req: errors.append(f"requestfailed: {req.url} {req.failure}"))

        # ---- Initial load ----
        page.goto(BASE + "/", wait_until="domcontentloaded")
        page.wait_for_function("document.querySelector('h1') && document.querySelector('h1').textContent.includes('VALLR')", timeout=15000)
        page.wait_for_function("document.querySelectorAll('.sample-btn').length >= 2", timeout=15000)
        page.wait_for_function(
            "document.querySelector('#hw-tag') && "
            "(document.querySelector('#hw-tag').textContent.includes('LAPTOP_CPU') || "
            "document.querySelector('#hw-tag').textContent.includes('GPU_FULL'))",
            timeout=20000,
        )
        assert "LAPTOP_CPU" in page.locator("#hw-tag").inner_text() or "GPU_FULL" in page.locator("#hw-tag").inner_text()

        # ---- Fixture layout preview (isolated test hook) ----
        page.goto(BASE + "/?fixture=1", wait_until="domcontentloaded")
        page.wait_for_selector("#fixture-banner:not(.hidden)", timeout=20000)
        page.wait_for_function(
            "document.querySelector('#card-block3 .sentence-quote') && "
            "document.querySelector('#card-block3 .sentence-quote').textContent.includes('lip-reading')",
            timeout=20000,
        )
        assert "AUDIO STRIPPED" in page.locator("#strip-badge").inner_text()
        assert "0 Audio Streams" in page.locator("#strip-badge").inner_text()
        assert page.locator("#wer-value").inner_text().strip() == "0.0%"
        assert page.locator("#match-status").inner_text().strip() == "PERFECT MATCH"

        page.wait_for_function(
            "!document.querySelector('#player-original [data-role=play]').disabled", timeout=20000
        )
        page.wait_for_function(
            "!document.querySelector('#player-recreated [data-role=play]').disabled", timeout=20000
        )
        done = page.locator("#stepper .step.done").count()
        assert done == 5, f"expected all 5 stepper stages done, got {done}"
        assert page.locator(".phoneme-chip").count() >= 4
        assert page.locator(".chip").count() >= 1
        assert page.locator("#synth-text").inner_text().strip().startswith("Hello world")

        # ---- History drawer ----
        page.click("#history-toggle")
        page.wait_for_selector("#history-drawer:not([hidden])")
        page.wait_for_selector(".history-item", timeout=10000)
        assert page.locator(".history-item").count() >= 1
        page.screenshot(path=str(OUT / "desktop_fixture_history.png"), full_page=True)
        page.click("#history-close")
        page.wait_for_function("document.querySelector('#history-drawer').hidden === true", timeout=5000)
        page.screenshot(path=str(OUT / "desktop_fixture.png"), full_page=True)

        # ---- Responsive screenshots ----
        page.set_viewport_size({"width": 1366, "height": 768})
        page.wait_for_timeout(350)
        page.screenshot(path=str(OUT / "laptop_fixture.png"), full_page=True)

        page.set_viewport_size({"width": 768, "height": 1024})
        page.wait_for_timeout(350)
        page.screenshot(path=str(OUT / "tablet_fixture.png"), full_page=True)

        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(350)
        overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        print("MOBILE_OVERFLOW_PX", overflow)
        page.screenshot(path=str(OUT / "mobile_fixture.png"), full_page=True)
        assert overflow <= 2, f"horizontal overflow at 390px: {overflow}px"

        # ---- Live job via sample clip button (real backend pipeline) ----
        page.set_viewport_size({"width": 1440, "height": 900})
        page.goto(BASE + "/", wait_until="domcontentloaded")
        page.wait_for_selector(".sample-btn", timeout=15000)
        silent_btn = page.locator(".sample-btn", has_text="Silent")
        if silent_btn.count() == 0:
            silent_btn = page.locator(".sample-btn")
        silent_btn.first.click()
        page.wait_for_function(
            "['COMPLETED','PARTIAL','ERROR'].some(s => document.querySelector('#pipeline-status-pill').textContent.includes(s))",
            timeout=180000,
        )
        page.wait_for_timeout(600)
        status_text = page.locator("#pipeline-status-pill").inner_text()
        print("LIVE_PIPELINE_STATUS", status_text)
        assert "ERROR" not in status_text, status_text
        assert "AUDIO STREAMS: 0" in page.locator("#footer-strip").inner_text()
        assert "SILENT INPUT" in page.locator("#match-status").inner_text()
        assert "0 Audio Streams" in page.locator("#strip-badge").inner_text()
        assert page.locator("#footer-job-id").inner_text().startswith("job_")
        page.screenshot(path=str(OUT / "desktop_live_job.png"), full_page=True)

        ctx.close()
        browser.close()

    print("PAGE_ERRORS", json.dumps(errors, indent=2))
    print("CONSOLE_ERRORS", json.dumps(console_errors, indent=2))
    assert not errors, f"page/request errors: {errors}"
    assert not console_errors, f"console errors: {console_errors}"
    print("UI_CHECK_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
