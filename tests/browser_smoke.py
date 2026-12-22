"""Real browser integration test; captures the completed scenario when requested."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
URL="http://127.0.0.1:8765"
def main():
    with tempfile.TemporaryDirectory() as tmp:
        env={**os.environ,"DEMO_DB":str(Path(tmp)/"demo.sqlite3"),"ENABLE_OLLAMA":"0"}
        server=subprocess.Popen([sys.executable,"-m","uvicorn","llm_eval.api:app","--host","127.0.0.1","--port","8765"],cwd=ROOT,env=env)
        try:
            for _ in range(100):
                try:
                    with urlopen(URL+"/health",timeout=1) as r:
                        if r.status==200:break
                except OSError:
                    if server.poll() is not None:raise RuntimeError("Demo server exited")
                    time.sleep(.1)
            else:raise RuntimeError("Demo server not healthy")
            with sync_playwright() as p:
                browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"),args=["--no-sandbox"])
                page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
                errors=[]
                page.on("pageerror",lambda exc:errors.append(str(exc)))
                page.goto(URL)
                page.get_by_role("button",name="Run evaluation").click()
                expect(page.locator("#accuracy")).to_have_text("80%")
                expect(page.locator("#gate")).to_have_text("PASSED")
                expect(page.locator("#abstention")).to_have_text("75%")
                page.locator("#case").select_option(index=3)
                expect(page.locator("#trace")).to_contain_text("candidate")
                with page.expect_download() as download:
                 page.get_by_role("button",name="Download evaluation JSON").click()
                assert download.value.suggested_filename=="evaluation.json"
                if os.getenv("BROWSER_SCREENSHOT"):
                    page.screenshot(path=os.environ["BROWSER_SCREENSHOT"],full_page=True,animations="disabled")
                page.set_viewport_size({"width":390,"height":844})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"),"mobile overflow"
                assert not errors,errors
                browser.close()
            print("Browser scenario, screenshot, mobile overflow, and page-error checks passed.")
        finally:
            server.terminate();server.wait(timeout=10)
if __name__=="__main__":main()
