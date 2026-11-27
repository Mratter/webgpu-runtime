"""Drive a real model through the static page. Store its text and acceptance check."""
import argparse
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from serve_web import WebHandler

def check(name):
    with ThreadingHTTPServer(("127.0.0.1",0),WebHandler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever,daemon=True).start()
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page()
        errors=[]
        def capture(message):
            if message.type in ("error","warning") and len(errors)<12:
                errors.append(message.text[:1600])
        page.on("console",capture)
        page.goto(f"http://127.0.0.1:{server.server_port}")
        if name=="whisper-tiny":
            page.locator("#clip").set_input_files(ROOT/"data/models/whisper-tiny/jfk.flac")
            button,status,output="transcribe","audio-status","transcript"
        elif name=="tinylm":
            button,status,output="train","train-status","loss-table"
        else:
            page.locator("#prompt").fill("The capital of France is")
            page.locator("#count").fill("3")
            button,status,output="generate","text-status","generated"
        page.locator("#"+button).click()
        page.wait_for_function("(id)=>/^(Completed|Failed)/.test(document.getElementById(id).textContent)",arg=status,timeout=600000)
        message=page.locator("#"+status).inner_text()
        text=page.locator("#"+output).inner_text()
        if name=="whisper-tiny":
            words=" ".join("".join(c if c.isalpha() else " " for c in text.lower()).split())
            expected="ask not what your country can do for you"
            passed=expected in words
        elif name=="tinylm":
            cfg=json.loads((ROOT/"data/tinylm/train.json").read_text())
            cells=page.locator("#loss-table tbody tr td:nth-child(2)").all_text_contents()
            losses=list(map(float,cells)); expected=cfg["losses"]
            passed=len(losses)==len(expected) and all(abs(x-y)<=cfg["atol"]+cfg["rtol"]*abs(y) for x,y in zip(losses,expected))
        else:
            expected="The capital of France is"
            passed=text.startswith(expected) and len(text)>len(expected)
        adapter=page.evaluate("""async()=>{const a=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});return a?{vendor:a.info.vendor,architecture:a.info.architecture,fallback:a.info.isFallbackAdapter}:null}""")
        record=dict(model=name,adapter=adapter,errors=errors,status=message,text=text,expected_phrase=expected,browser=browser.version,
                    passed=bool(passed and message.startswith("Completed")))
        if name=="tinylm":
            record.update(losses=losses,expected=expected,atol=cfg["atol"],rtol=cfg["rtol"])
        (ROOT/"results"/f"browser-{name}.json").write_text(json.dumps(record,indent=2)+"\n")
        browser.close()
        server.shutdown()
        print(record)
        return record["passed"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["gpt2","whisper-tiny","tinylm"])
    raise SystemExit(int(not check(parser.parse_args().model)))
