# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright==1.65.2"]
# ///
"""Exercise the published WASM kernels in Chrome against a local Pages build."""

import argparse
import re
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote

from playwright.sync_api import sync_playwright


@contextmanager
def editor(context, base, name):
    with context.new_page() as page:
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{base}/edit/{name}.html", wait_until="domcontentloaded")
        page.locator(".cm-editor").first.wait_for(state="attached")
        page.keyboard.press("ControlOrMeta+Shift+r")  # Run all stale cells.
        try:
            yield page
        finally:
            page.locator('[data-status="running"], [data-status="queued"]').first.wait_for(state="hidden")
            for cell in page.locator(".marimo-cell.has-error").all():
                errors.append(cell.locator('[data-cell-role="output"]').inner_text())
            if errors:
                raise AssertionError(f"{name} reported errors:\n" + "\n".join(errors))


@contextmanager
def app(context, base, path):
    with context.new_page() as page:
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{base}/{path}", wait_until="domcontentloaded")
        try:
            yield page
        finally:
            page.locator('[data-status="running"], [data-status="queued"]').first.wait_for(state="hidden")
            for cell in page.locator(".marimo-cell.has-error").all():
                errors.append(cell.locator('[data-cell-role="output"]').inner_text())
            if errors:
                raise AssertionError(f"{path} reported errors:\n" + "\n".join(errors))


def check(context, base, site):
    with editor(context, base, "participant_summary") as page:
        page.get_by_text("95 of 95 participants", exact=True).wait_for()
        page.locator("select:has(option[value='F']):has(option[value='M'])").first.select_option(label="F")
        page.get_by_text("56 of 95 participants", exact=True).wait_for()
        print("Cohort filter returned the expected 56 participants.", flush=True)

    with editor(context, base, "exploration") as page:
        page.get_by_text("4 of 4 participants", exact=True).wait_for()
        page.locator("select:has(option[value='2']):has(option[value='10'])").first.select_option(label="2")
        player = page.frame_locator('iframe[srcdoc*="Comfortable walking · Trial 2"]').first
        player.locator("#play").click()
        player.locator("#play", has_text="Pause").wait_for()
        print("Selected the second walking trial and started playback.", flush=True)

    with editor(context, base, "scans") as page:
        page.locator("marimo-dropdown select").first.select_option(label="s002")
        page.wait_for_function(
            """() => [...document.querySelectorAll('marimo-table,marimo-dataframe,table')].some(
                el => el.outerHTML.includes('38130') || el.outerHTML.includes('38,130'))""",
            timeout=150_000,
        )
        print("The selected left-foot mesh contains 38,130 triangles.", flush=True)

    detailed = {"participant_summary", "exploration", "scans"}
    for html_page in sorted((site / "edit").glob("*.html")):
        name = html_page.stem
        if name in detailed:
            continue
        with editor(context, base, name) as page:
            page.locator('[data-cell-role="output"] h1').first.wait_for(state="visible")
            page.locator(
                '[data-status="stale"], [data-status="running"], [data-status="queued"]'
            ).first.wait_for(state="hidden")
            print(f"Smoke-checked {name} in Pyodide without errors.", flush=True)

    with app(context, base, "examples/dashboard/dashboard.html") as page:
        page.locator("h2", has_text="Peak pressure along the walkway").wait_for()
        page.locator("h2", has_text="Gait forces and centre of pressure").wait_for()
        page.locator("select:has(option[value='Quiet standing'])").first.select_option(
            label="Quiet standing"
        )
        page.locator("h3", has_text="Mean pressure during standing").wait_for()
        page.locator("h2", has_text="Vertical ground reaction force over time").wait_for()
        print("Dashboard loaded walking data and switched to quiet standing.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--checkout-assets", type=Path, metavar="DIR",
                        help="Serve the wheels and pressure sample from DIR when testing a pull request")
    parser.add_argument("--zenodo-mirror", type=Path, metavar="DIR",
                        help="Serve verified Zenodo 24544934 files from local DIR with HTTP range support")
    args = parser.parse_args()
    handler = partial(SimpleHTTPRequestHandler, directory=str(args.site.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with (sync_playwright() as playwright,
                  playwright.chromium.launch(channel="chrome") as browser,
                  browser.new_context() as context):
                context.set_default_timeout(150_000)
                if args.zenodo_mirror:
                    mirror_dir = args.zenodo_mirror.resolve()

                    def serve_zenodo(route):
                        req = route.request
                        if req.method == "OPTIONS":
                            route.fulfill(
                                status=204,
                                headers={
                                    "Access-Control-Allow-Origin": "*",
                                    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
                                    "Access-Control-Allow-Headers": "Range",
                                },
                            )
                            return
                        match = re.search(r"/files/([^/]+)/content$", req.url)
                        target = mirror_dir / unquote(match[1]) if match else None
                        if target is None or not target.is_file():
                            route.fulfill(status=404, headers={"Access-Control-Allow-Origin": "*"})
                            return
                        size = target.stat().st_size
                        headers = {
                            "Access-Control-Allow-Origin": "*",
                            "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges",
                            "Accept-Ranges": "bytes",
                        }
                        range_hdr = req.headers.get("range", "")
                        rm = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr)
                        if rm:
                            first, last = rm.groups()
                            start = int(first) if first else max(0, size - int(last))
                            end = min(int(last), size - 1) if first and last else size - 1
                            length = end - start + 1
                            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                            headers["Content-Length"] = str(length)
                            if req.method == "HEAD":
                                route.fulfill(status=206, headers=headers, body=b"")
                            else:
                                with target.open("rb") as stream:
                                    stream.seek(start)
                                    body = stream.read(length)
                                route.fulfill(status=206, headers=headers, body=body)
                        else:
                            headers["Content-Length"] = str(size)
                            if req.method == "HEAD":
                                route.fulfill(status=200, headers=headers, body=b"")
                            else:
                                route.fulfill(status=200, headers=headers, path=target)

                    context.route(
                        re.compile(r"^https://zenodo\.org/api/records/24544934/files/[^/]+/content$"),
                        serve_zenodo,
                    )
                served = set()
                if args.checkout_assets:
                    assets = {wheel.name: wheel for wheel in args.checkout_assets.glob("*.whl")}
                    if not assets:
                        raise ValueError(f"No wheels in {args.checkout_assets}")
                    sample = args.checkout_assets / "pressure-sample.zip"
                    assets[sample.name] = sample

                    def serve_asset(route):
                        name = route.request.url.rsplit("/", 1)[1]
                        route.fulfill(path=assets[name], headers={"Access-Control-Allow-Origin": "*"})
                        served.add(name)

                    context.route(re.compile(r"^https://raw\.githubusercontent\.com/BMClab/ppds/"
                                             r"[0-9a-f]{40}/(?:notebook-assets/)?(?:[^/]+\.whl|pressure-sample\.zip)$"),
                                  serve_asset)
                check(context, f"http://127.0.0.1:{server.server_port}", args.site.resolve())
                if args.checkout_assets and served != assets.keys():
                    raise AssertionError(f"Expected Chrome to request {sorted(assets)}, served {sorted(served)}")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
