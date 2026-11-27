"""Drive a real model through the static page. Store its text and acceptance check."""

import argparse
import json
from local_server import serving
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from serve_web import WebHandler


def gpt_reference():
    import numpy as np
    import onnxruntime as ort
    from models import inputs_for

    root = ROOT / "data/models/gpt2"
    vocab = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))["model"][
        "vocab"
    ]
    pieces = ["The", "\u0120capital", "\u0120of", "\u0120France", "\u0120is"]
    ids = [vocab[p] for p in pieces]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    feed = inputs_for("gpt2", session)
    for _ in range(3):
        feed["input_ids"] = np.array([ids], np.int64)
        if "attention_mask" in feed:
            feed["attention_mask"] = np.ones((1, len(ids)), np.int64)
        if "position_ids" in feed:
            feed["position_ids"] = np.arange(len(ids), dtype=np.int64)[None, :]
        logits = session.run(["logits"], feed)[0]
        choice = int(np.argmax(logits[0, -1]))
        if choice == 50256:
            break
        ids.append(choice)
    reverse = {i: s for s, i in vocab.items()}
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    order = visible + [b for b in range(256) if b not in visible]
    alphabet = dict(
        zip(
            map(chr, visible + list(range(256, 256 + 256 - len(visible)))),
            order,
            strict=True,
        )
    )
    return bytes(alphabet[c] for i in ids for c in reverse[i]).decode("utf-8"), ids


def check(name):
    reference = gpt_reference() if name == "gpt2" else None
    with (
        serving(WebHandler) as server,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        errors = []

        def capture(message):
            if message.type in ("error", "warning") and len(errors) < 12:
                errors.append(message.text[:1600])

        page.on("console", capture)
        page.goto(f"http://127.0.0.1:{server.server_port}")
        if name == "whisper-tiny":
            button, status, output = "transcribe", "audio-status", "transcript"
        elif name == "tinylm":
            page.locator("#duration").select_option("all")
            button, status, output = "train", "train-status", "loss-table"
        else:
            page.locator("#prompt").fill("The capital of France is")
            page.locator("#count").fill("3")
            button, status, output = "generate", "text-status", "generated"
        page.locator("#" + button).click()
        if name == "tinylm":
            cfg = json.loads((ROOT / "data/tinylm/train.json").read_text())
            for step in range(cfg["steps"]):
                page.wait_for_function(
                    "(i)=>document.querySelectorAll('#loss-table tbody tr').length>i || document.querySelector('#train-status').textContent.startsWith('Failed')",
                    arg=step, timeout=180000,
                )
                if page.locator("#train-status").inner_text().startswith("Failed"):
                    break
        page.wait_for_function(
            "(id)=>/^(Completed|Failed)/.test(document.getElementById(id).textContent)",
            arg=status,
            timeout=600000,
        )
        message = page.locator("#" + status).inner_text()
        text = page.locator("#" + output).inner_text()
        if name == "whisper-tiny":
            words = " ".join(
                "".join(c if c.isalpha() else " " for c in text.lower()).split()
            )
            expected = "and so my fellow americans ask not what your country can do for you ask what you can do for your country"
            passed = expected == words
        elif name == "tinylm":
            cfg = json.loads((ROOT / "data/tinylm/train.json").read_text())
            cells = page.locator(
                "#loss-table tbody tr td:nth-child(2)"
            ).all_text_contents()
            losses = list(map(float, cells))
            expected = cfg["losses"]
            passed = len(losses) == len(expected) and all(
                abs(x - y) <= cfg["atol"] + cfg["rtol"] * abs(y)
                for x, y in zip(losses, expected)
            )
        else:
            expected, ids = reference
            passed = text == expected
        adapter = page.evaluate(
            """async()=>{const a=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});return a?{vendor:a.info.vendor,architecture:a.info.architecture,fallback:a.info.isFallbackAdapter}:null}"""
        )
        record = dict(
            model=name,
            adapter=adapter,
            errors=errors,
            status=message,
            text=text,
            expected_phrase=expected,
            browser=browser.version,
            passed=bool(passed and message.startswith("Completed")),
        )
        if name == "gpt2":
            record["oracle_token_ids"] = ids
        if name == "tinylm":
            seconds = page.locator("#loss-table tbody tr").evaluate_all(
                "rows => rows.map(row => Number(row.dataset.seconds))"
            )
            record.update(
                optimizer_device="WebGPU", seconds=seconds,
                tokens_per_second=(len(losses)*cfg["batch_size"]*cfg["context"]/sum(seconds)) if seconds else None,
                losses=losses, expected=expected, atol=cfg["atol"], rtol=cfg["rtol"]
            )
        (ROOT / "results" / f"browser-{name}.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        browser.close()
        print(record)
        return record["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["gpt2", "whisper-tiny", "tinylm"])
    name = parser.parse_args().model
    try:
        passed = check(name)
    except Exception as exc:
        (ROOT / "results" / f"browser-{name}.json").write_text(
            json.dumps({"model": name, "passed": False, "reason": str(exc)}, indent=2)
            + "\n"
        )
        raise
    raise SystemExit(int(not passed))
