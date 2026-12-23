"""Record the README demo GIF from the real app (step 6).

    make install-demo      # once: Playwright + Chromium (~150 MB)
    make demo-gif          # -> reports/readme/app_demo.gif  (one API call, well under 1 cent)

What it does:
1. starts the Streamlit app on a spare port, headless (no window opens);
2. drives a real Chromium browser like a user: looks at the page, scrolls to the question box,
   types a question, clicks Ask, waits for the answer, scrolls through the answer and sources;
3. takes a screenshot at each moment and stitches them into an optimised GIF;
4. stops the app.

The question is the one the hero shows (draft Annex 22 and generative AI in GMP): the evaluation
answered it with citations, so the demo shows the normal path. The answer is generated live, so
its wording can differ slightly from run to run. The call is logged in logs/audit.jsonl like any
other app answer.
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP = PROJECT_ROOT / "app" / "streamlit_app.py"
OUT = PROJECT_ROOT / "reports" / "readme" / "app_demo.gif"
PORT = 8599
VIEWPORT = {"width": 1280, "height": 800}
GIF_WIDTH = 960  # GitHub shows READMEs about 900 px wide
QUESTION = (
    "Can generative AI or LLMs be used in critical GMP applications under the draft Annex 22?"
)
MAX_WAIT_FRAMES = 4  # the model load + answer can take a while; keep only a few spinner frames


# --- Frames -> GIF (pure functions, unit-tested) -----------------------------------------------------
def resize(image: Image.Image, width: int = GIF_WIDTH) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)


def sample(items: list, n: int) -> list:
    """At most n items, evenly spaced, always keeping the first and the last."""
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[-1]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def shared_palette(images: list[Image.Image], colors: int) -> Image.Image:
    """Palette built from a strip of up to 8 frames, so colours that appear only in some frames
    (e.g. the yellow highlight in the hero) are kept."""
    picks = sample(images, 8)
    width = max(im.width for im in picks)
    strip = Image.new("RGB", (width, sum(im.height for im in picks)), "white")
    y = 0
    for im in picks:
        strip.paste(im, (0, y))
        y += im.height
    return strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)


def build_gif(frames: list[tuple[Image.Image, int]], path: Path, colors: int = 128) -> Path:
    """frames: (image, milliseconds). One shared palette keeps colours stable across frames."""
    images = [resize(img) for img, _ in frames]
    durations = [ms for _, ms in frames]
    palette = shared_palette(images, colors)
    quantized = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=durations,
                      loop=0, optimize=True, disposal=1)  # fmt: skip
    return path


# --- The app process -----------------------------------------------------------------------------------
def start_app(port: int = PORT) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless=true",
           f"--server.port={port}", "--browser.gatherUsageStats=false"]  # fmt: skip
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)  # fmt: skip
    url = f"http://localhost:{port}/_stcore/health"
    for _ in range(120):
        try:
            if urllib.request.urlopen(url, timeout=1).status == 200:  # noqa: S310 (localhost)
                return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("The app did not start within 60 s (try `make app` to see the error).")


# --- The recorded flow ----------------------------------------------------------------------------------
class Recorder:
    def __init__(self, page):
        self.page = page
        self.frames: list[tuple[Image.Image, int]] = []

    def shot(self, ms: int) -> None:
        png = self.page.screenshot(type="png")
        self.frames.append((Image.open(io.BytesIO(png)).convert("RGB"), ms))

    def scroll(self, pixels: int, steps: int, ms: int = 120) -> None:
        """Smooth scroll with the mouse wheel over the page, one frame per step."""
        self.page.mouse.move(VIEWPORT["width"] // 2, VIEWPORT["height"] // 2)
        for _ in range(steps):
            self.page.mouse.wheel(0, pixels / steps)
            self.page.wait_for_timeout(90)
            self.shot(ms)

    def scroll_to(self, locator, top: int, steps: int = 5) -> None:
        """Scroll smoothly until the element sits `top` pixels below the top of the window."""
        box = locator.bounding_box()
        if box is not None and abs(box["y"] - top) > 10:
            self.scroll(box["y"] - top, steps=steps)


def record(port: int = PORT, out: Path = OUT, answer_timeout_s: int = 180) -> Path:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
        page.goto(f"http://localhost:{port}", wait_until="networkidle")
        page.get_by_text("Find the guideline passage behind every answer").wait_for()
        page.wait_for_timeout(800)
        rec = Recorder(page)

        # 1. The landing page: what it is, with a real cited example
        rec.shot(2600)

        # 2. Scroll to the question box
        box = page.get_by_label("Your question")
        target = box.bounding_box()["y"] - 260
        rec.scroll(target, steps=6)
        rec.shot(900)

        # 3. Type the question, a few characters per frame
        box.click()
        for i in range(0, len(QUESTION), 6):
            box.press_sequentially(QUESTION[i : i + 6], delay=15)
            rec.shot(90)
        box.press("Control+Enter")  # commit the text so the Ask button becomes active
        ask = page.get_by_role("button", name="Ask", exact=True)
        page.wait_for_function("b => !b.disabled", arg=ask.element_handle(), timeout=10_000)
        rec.shot(700)

        # 4. Ask and wait for the answer (spinner frames sampled)
        ask.click()
        waiting = []
        deadline = time.time() + answer_timeout_s
        sources = page.get_by_text("Sources to verify")
        while time.time() < deadline and not sources.is_visible():
            page.wait_for_timeout(700)
            waiting.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), 450))
        if not sources.is_visible():
            browser.close()
            raise RuntimeError("No answer within the timeout: check the API key in .env.")
        rec.frames += sample(waiting, MAX_WAIT_FRAMES)
        page.wait_for_timeout(600)

        # 5. The answer: question, status and topic at the top, the cited statements below
        rec.scroll_to(sources, top=330, steps=4)
        rec.shot(3000)
        # 6. Answer and sources side by side
        rec.scroll_to(sources, top=70, steps=5)
        rec.shot(3000)
        # 7. The cited passage itself, with the button that opens the PDF at the page
        link = page.get_by_role("link", name=re.compile("source PDF")).first
        if link.count():
            rec.scroll_to(link, top=VIEWPORT["height"] - 200, steps=5)
        else:
            rec.scroll(400, steps=5)
        rec.shot(4000)
        browser.close()

    return build_gif(rec.frames, out, colors=224)  # more colours: keeps the green status badge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record the README demo GIF from the real app.")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    proc = start_app(args.port)
    try:
        path = record(args.port)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
    print(f"Wrote {path.relative_to(PROJECT_ROOT)} ({path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
