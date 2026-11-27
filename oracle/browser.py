"""Run the web page in Edge and compare the displayed matrix with the ONNX fixture."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

import numpy as np
import onnx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
pin = json.loads((ROOT / "scripts/onnx.json").read_text())
case = ROOT / "vendor" / ("node-" + pin["tag"]) / "test_matmul_2d"
expected = onnx.numpy_helper.to_array(onnx.load_tensor(case / "test_data_set_0/output_0.pb"))
with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=ROOT / "web")) as server:
    Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}")
        page.get_by_role("button", name="Run matrix product").click()
        page.wait_for_function("document.querySelector('#status').textContent.match(/^(Completed|Failed)/)", timeout=60000)
        status = page.locator("#status").inner_text()
        if not status.startswith("Completed"):
            raise RuntimeError(status)
        result = json.loads(page.locator("#values").inner_text())
        actual = np.array(result["float32"], dtype=np.float32).reshape(result["shape"])
        passed = actual.shape == expected.shape and np.allclose(actual, expected, atol=1e-6, rtol=1e-5)
        record = dict(browser=browser.version, status=status, case=case.name, actual=actual.tolist(),
                      expected=expected.tolist(), passed=bool(passed), atol=1e-6, rtol=1e-5)
        (ROOT / "results/browser.json").write_text(json.dumps(record, indent=2) + "\n")
        browser.close()
    server.shutdown()
if not passed:
    raise SystemExit("Browser matrix product differs")
print(status)
