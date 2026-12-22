"""Render the README banner (docs/silnitride.png) from docs/banner/banner.html.

Uses a headless Chromium / Chrome. The browser is located from CHROME_BIN,
then PLAYWRIGHT_BROWSERS_PATH, then common executable names on PATH.

    python scripts/render_banner.py            # writes docs/silnitride.png
    python scripts/render_banner.py out.png    # custom output path
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "docs", "banner", "banner.html")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "docs", "silnitride.png")
WIDTH, HEIGHT, SCALE = 1600, 900, 2


def find_chromium() -> str | None:
    candidates = [os.environ.get("CHROME_BIN")]
    browsers_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if browsers_path:
        candidates += glob.glob(os.path.join(browsers_path, "chromium*", "chrome-linux*", "chrome"))
        candidates.append(os.path.join(browsers_path, "chromium"))
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome"):
        candidates.append(shutil.which(name))
    for candidate in candidates:
        if candidate and os.path.exists(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def render(output: str = DEFAULT_OUTPUT) -> str:
    chromium = find_chromium()
    if chromium is None:
        raise SystemExit("No Chromium/Chrome found. Set CHROME_BIN to a browser executable.")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                chromium, "--headless=new", "--no-sandbox", "--disable-gpu",
                "--hide-scrollbars", f"--user-data-dir={profile}",
                f"--force-device-scale-factor={SCALE}",
                f"--window-size={WIDTH},{HEIGHT}",
                f"--screenshot={output}",
                f"file://{SOURCE}",
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
        )
    if not os.path.exists(output):
        raise SystemExit("Chromium exited without writing the screenshot.")
    return output


if __name__ == "__main__":
    path = render(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTPUT)
    print(f"Rendered {path} ({os.path.getsize(path) / 1024:.0f} KiB)")
