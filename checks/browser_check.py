"""Optional native Chromium smoke test. Install Playwright separately."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web_app import Handler, HTTPServer  # noqa: E402


def main():
    with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as work:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=os.getenv("CHROMIUM_EXECUTABLE_PATH") or None
                )
                base = f"http://127.0.0.1:{server.server_port}"
                page = browser.new_page(viewport={"width": 390, "height": 844})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(base)
                expect(page.get_by_role("heading", name="Laptop LLM Budget Planner")).to_be_visible()
                with page.expect_response(base + "/api/evaluate") as response:
                    page.get_by_role("button", name="Cloud Qwen · 512 context").click()
                assert response.value.ok
                expect(page.get_by_role("heading", name="Within the observed budget")).to_be_visible()
                expect(page.get_by_text("20 / 0", exact=True)).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

                # Not a predefined sample click: select a genuine external file carrying
                # observed runs but a new and deliberately failing memory budget.
                measured = ROOT / "evidence/qwen-context-request-512.json"
                bundle = json.loads(measured.read_bytes())
                bundle["budget"] = {"ram_mib": 256, "reserve_mib": 0, "max_ttft_ms": 2500}
                imported = Path(work) / "local-256-mib.json"
                imported.write_text(json.dumps(bundle), encoding="utf-8")
                page.get_by_label("Profile bundle", exact=False).set_input_files(imported)
                expect(page.get_by_role("heading", name="Over budget")).to_be_visible()
                expect(page.get_by_text("local-256-mib.json", exact=False)).to_be_visible()
                with page.expect_download() as pending:
                    page.get_by_role("button", name="Download JSON report").click()
                result = json.loads(Path(pending.value.path()).read_bytes())
                assert result["decision"] == "over_budget"
                assert result["profile"]["successful_runs"] == 20

                page.get_by_text("Hardware, runner and workload settings").click()
                page.get_by_label("CPU", exact=True).fill("Different laptop CPU")
                page.get_by_role("button", name="Evaluate budget").click()
                expect(page.get_by_role("heading", name="Not verified")).to_be_visible()
                expect(page.get_by_text("No exact measurements match", exact=False)).to_be_visible()
                expect(page.get_by_text("Max observed peak RSS")).to_have_count(0)
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

                invalid = Path(work) / "invalid.json"
                invalid.write_text('{"model":{},"model":{}}', encoding="utf-8")
                page.get_by_label("Profile bundle", exact=False).set_input_files(invalid)
                expect(page.get_by_role("alert")).to_contain_text("duplicate JSON field")
                expect(page.get_by_role("heading", name="Not verified")).to_have_count(0)

                page.set_viewport_size({"width": 1366, "height": 900})
                page.get_by_role("button", name="Estimate-only example").click()
                expect(page.get_by_role("heading", name="Not verified")).to_be_visible()
                expect(page.get_by_text("48.00 MiB", exact=True)).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                assert not errors, errors
                browser.close()
        finally:
            server.shutdown()
            thread.join()
    print("Chromium smoke passed: measured example, real-file upload, budget failure, "
          "JSON export, exact-match miss, invalid bundle, estimate, and mobile/desktop overflow.")


if __name__ == "__main__":
    main()
