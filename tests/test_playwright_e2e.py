"""End-to-end headless Chromium browser tests (`v0.5.0` Dash app + modular GitHub Pages Research Workbench)."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import socket
import threading
import zipfile

import pytest
from werkzeug.serving import make_server

from openimpala_hub.app.server import create_dash_app

# Reject decorative pictographic emojis while allowing standard math/scientific symbols (µ, τ, ε, ·, –)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_browser_v04_baselab_signature_porousdiff_xray_and_downloads(tmp_path: Path) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    import numpy as np
    from basecoat import Volume, write_volume

    dash_app = create_dash_app(warm_start=True, warm_shape=(28, 28, 28))
    port = _free_port()
    srv = make_server("127.0.0.1", port, dash_app.server, threaded=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        with playwright.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
            except Exception as exc:
                pytest.skip(f"Headless Chromium binary unavailable on runner: {exc}")

            context = browser.new_context(accept_downloads=True, viewport={"width": 1440, "height": 920})
            page = context.new_page()
            js_errors: list[str] = []
            server_errors: list[str] = []
            page.on("pageerror", lambda err: js_errors.append(str(err)))
            page.on(
                "response",
                lambda resp: server_errors.append(f"{resp.status} {resp.url}")
                if resp.status >= 500
                else None,
            )

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.wait_for_selector("#results-summary-table tr", timeout=15000)

            bg_light = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
            assert bg_light == "rgb(252, 208, 177)"
            body_txt = page.evaluate("() => document.body.innerText")
            assert _EMOJI_RE.search(body_txt) is None

            prev_tech = page.locator("#tech-telemetry-line").text_content() or ""
            page.locator("#run-generate-btn").click()
            page.wait_for_function(
                """(prev) => {
                    const tech = document.querySelector('#tech-telemetry-line')?.textContent || '';
                    const sub = document.querySelector('#active-sample-subtitle')?.innerText || '';
                    return tech !== '' && tech !== prev && sub.includes('Carbon Felt');
                }""",
                arg=prev_tech,
                timeout=25000,
            )
            with page.expect_download(timeout=25000) as vol_dl:
                page.locator("#save-volume-btn").click()
            vol_zip = tmp_path / vol_dl.value.suggested_filename
            vol_dl.value.save_as(str(vol_zip))
            with zipfile.ZipFile(vol_zip, "r") as zf:
                assert any(name.endswith(".zattrs") for name in zf.namelist())

            page.locator("#theme-toggle-btn").click()
            page.wait_for_function(
                "() => getComputedStyle(document.body).backgroundColor === 'rgb(34, 34, 34)'",
                timeout=5000,
            )
            page.locator("#theme-toggle-btn").click()
            page.wait_for_function(
                "() => getComputedStyle(document.body).backgroundColor === 'rgb(252, 208, 177)'",
                timeout=5000,
            )

            page.locator("#sample-mode-radio").get_by_text("X-ray Scans").click()
            page.wait_for_function(
                "() => document.querySelector('#primary-caption-left')?.innerText.includes('XY slice')",
                timeout=15000,
            )
            img_src = page.locator("#primary-slice-img").get_attribute("src") or ""
            assert img_src.startswith("data:image/png;base64,")

            page.locator("#simulate-roi-btn").click()
            page.wait_for_function(
                "() => document.querySelector('#active-sample-subtitle')?.innerText.includes('X-ray region')",
                timeout=25000,
            )

            page.locator("#main-view-tabs").get_by_text("Compare").click()
            page.wait_for_function(
                "() => (document.querySelector('#cmp-left-img')?.getAttribute('src') || '').startsWith('data:image/png;base64,') && (document.querySelector('#cmp-right-img')?.getAttribute('src') || '').startsWith('data:image/png;base64,')",
                timeout=15000,
            )

            page.locator("#main-view-tabs").get_by_text("Discharge & Pores").click()
            page.wait_for_selector("#electrochem-graph .main-svg", state="visible", timeout=15000)
            page.wait_for_function(
                "() => document.querySelectorAll('#morphology-graph g.trace').length >= 3",
                timeout=15000,
            )

            page.locator("#main-view-tabs").get_by_text("Plan Scans").click()
            page.wait_for_selector("#gp-steering-graph .main-svg", state="visible", timeout=15000)
            assert "Suggested next load:" in page.locator("#gp-recommendation-banner").inner_text()

            page.locator("#main-view-tabs").get_by_text("Guide").click()
            page.locator("#preset-btn-cube").click()
            page.wait_for_function(
                "() => document.querySelector('#guide-cards-container')?.innerText.includes('DONE')",
                timeout=20000,
            )

            page.locator("#main-view-tabs").get_by_text("Slices").click()
            page.locator("#sample-mode-radio").get_by_text("Upload").click()
            rng = np.random.default_rng(3)
            grey = np.where(rng.random((20, 20, 20)) < 0.70, 30, 210).astype(np.uint8)
            sample_tif = tmp_path / "browser_xct.tif"
            write_volume(Volume.from_array(grey, voxel_size_um=None), sample_tif)

            page.locator("#upload-volume-box input[type='file']").set_input_files(str(sample_tif))
            page.wait_for_function(
                "() => document.querySelector('#upload-status-text')?.innerText.includes('browser_xct.tif')",
                timeout=15000,
            )
            page.locator("#run-upload-btn").click()
            page.wait_for_function(
                "() => document.querySelector('#active-sample-subtitle')?.innerText.includes('browser_xct.tif')",
                timeout=20000,
            )

            with page.expect_download(timeout=25000) as dl_info:
                page.locator("#export-bundle-btn").click()
            dl_file = tmp_path / dl_info.value.suggested_filename
            dl_info.value.save_as(str(dl_file))
            with zipfile.ZipFile(dl_file, "r") as zf:
                assert {
                    "manifest.json",
                    "metrics.json",
                    "bpx_parameters.json",
                    "reproduce.py",
                }.issubset(set(zf.namelist()))

            assert server_errors == [], f"Unexpected HTTP 5xx callback errors: {server_errors}"
            assert js_errors == [], f"Unexpected browser JS errors: {js_errors}"
            context.close()
            browser.close()
    finally:
        srv.shutdown()


def test_static_github_pages_ome_zarr_http_chunk_streaming(tmp_path: Path) -> None:
    """Serve modular `docs_site/` over HTTP and verify Web Worker solver, 3D DDA ray-cast, ring-audited XCT, and Python export."""
    playwright = pytest.importorskip("playwright.sync_api")
    import numpy as np

    docs_dir = Path(__file__).resolve().parents[1] / "docs_site"
    assert (docs_dir / "data" / "openimpala_ceramic_100.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "dls_i12_451kpa.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "dls_i13_zn13x_capillary.ome.zarr" / "0" / ".zarray").is_file()
    # Corrupted rotation-centre 238 kPa bullseye must remain quarantined
    assert not (docs_dir / "data" / "dls_i12_238kpa.ome.zarr").exists()

    port = _free_port()
    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        with playwright.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
            except Exception as exc:
                pytest.skip(f"Headless Chromium binary unavailable on runner: {exc}")

            page = browser.new_page(viewport={"width": 1440, "height": 920})
            js_errors: list[str] = []
            bad_http: list[tuple[int, str]] = []
            page.on("pageerror", lambda err: js_errors.append(str(err)))
            page.on("response", lambda r: bad_http.append((r.status, r.url)) if r.status >= 400 else None)

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.wait_for_function(
                "() => document.querySelector('#results-table')?.innerText.includes('Open pore space')",
                timeout=20000,
            )
            assert page.evaluate("fetch('./favicon.ico').then(r => r.status)") == 200

            non_black = page.evaluate(
                """() => {
                    const c = document.getElementById('slice-canvas');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let lit = 0;
                    for (let i = 0; i < d.length; i += 16) {
                        if (d[i] + d[i+1] + d[i+2] > 35) lit++;
                    }
                    return lit / (d.length / 16);
                }"""
            )
            assert non_black > 0.30, f"Expected rendered boot slice canvas, got non_black={non_black:.3f}"

            def _read_eps_and_tau() -> tuple[float, float]:
                return tuple(
                    page.evaluate(
                        """() => {
                            const rows = Array.from(document.querySelectorAll('#results-table tr'));
                            const er = rows.find(el => el.innerText.includes('Open pore space'));
                            const tr = rows.find(el => el.innerText.includes('Pathway tortuosity'));
                            const eps = parseFloat(er?.querySelector('.metric-val')?.innerText || '0');
                            const tau = parseFloat(tr?.querySelector('.metric-val')?.innerText || '99');
                            return [eps, tau];
                        }"""
                    )
                )

            eps_195, tau_195 = _read_eps_and_tau()
            assert 58.0 <= eps_195 <= 78.0 and 1.2 <= tau_195 <= 2.6

            # Verify 3-axis anisotropy > 1.05 and bridged 26-connected solid conduction on 64^3 PAN felt
            aniso_val, sig_val = page.evaluate(
                """() => {
                    const rows = Array.from(document.querySelectorAll('#results-table tr'));
                    const ar = rows.find(el => el.innerText.includes('In-plane & anisotropy'));
                    const sr = rows.find(el => el.innerText.includes('Solid electrical wiring'));
                    return [
                        parseFloat(ar?.querySelector('.metric-val')?.innerText || '0'),
                        parseFloat(sr?.querySelector('.metric-val')?.innerText || '0')
                    ];
                }"""
            )
            assert aniso_val > 1.05, f"Expected transverse anisotropy > 1.05, got {aniso_val}"
            assert sig_val > 0.01, f"Expected bridged 26-connected solid wiring, got {sig_val}"

            # Verify monotonic compression trend across 45 -> 195 -> 451 kPa at 64^3
            page.locator("[data-kpa-pill='45']").click()
            page.wait_for_function("() => !document.querySelector('[data-kpa-pill=\"45\"]').disabled", timeout=15000)
            eps_45, tau_45 = _read_eps_and_tau()

            page.locator("[data-kpa-pill='451']").click()
            page.wait_for_function("() => !document.querySelector('[data-kpa-pill=\"451\"]').disabled", timeout=15000)
            eps_451, tau_451 = _read_eps_and_tau()
            assert eps_45 > eps_195 > eps_451, f"Non-monotonic porosity: {eps_45}, {eps_195}, {eps_451}"
            assert tau_45 < tau_195 < tau_451, f"Non-monotonic tortuosity: {tau_45}, {tau_195}, {tau_451}"

            # Verify Guide exercises: cube (tau=1.000), BCC Maxwell lattice, and 35% 3-phase cathode
            page.locator("#top-nav [data-tab='guide']").click()
            page.locator("button[data-preset='cube']").click()
            page.wait_for_function("() => document.querySelector('#guide-cards')?.innerText.includes('τ = 1.000')", timeout=15000)
            eps_cube, tau_cube = _read_eps_and_tau()
            assert eps_cube == pytest.approx(100.0, abs=0.1)
            assert tau_cube == pytest.approx(1.0, abs=0.002)

            page.locator("button[data-preset='cathode']").click()
            page.wait_for_function("() => document.querySelector('#sample-subtitle')?.innerText.includes('Calendered NMC')", timeout=20000)
            eps_cath, _ = _read_eps_and_tau()
            assert 34.0 <= eps_cath <= 36.5, f"Expected ~35% cathode porosity, got {eps_cath}%"

            # Verify interactive 3D DDA Ray-Cast View + mouse drag orbit
            page.locator("#top-nav [data-tab='view3d']").click()
            lit_3d = page.evaluate(
                """() => {
                    const c = document.getElementById('canvas-3d');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let lit = 0;
                    for (let i = 0; i < d.length; i += 16) {
                        if (d[i] + d[i+1] + d[i+2] > 40) lit++;
                    }
                    return lit / (d.length / 16);
                }"""
            )
            assert 0.05 <= lit_3d <= 0.85, f"Expected lit 3D DDA volume projection, got lit_3d={lit_3d:.3f}"
            box3d = page.locator("#canvas-3d").bounding_box()
            assert box3d is not None
            page.mouse.move(box3d["x"] + 200, box3d["y"] + 200)
            page.mouse.down()
            page.mouse.move(box3d["x"] + 260, box3d["y"] + 180)
            page.mouse.up()
            assert page.locator("#val-3d-angle").inner_text() != "38°"

            # Verify Discharge & Overpotential Waterfall tab
            page.locator("#top-nav [data-tab='pores']").click()
            assert "overpotential waterfall" in page.locator("#pores-ov-heading").inner_text().lower()

            # Verify Real XCT OME-Zarr streaming (OpenImpala 100^3 ceramic & DLS I13-2 Zeolite 13X Carman-Kozeny)
            page.locator("#top-nav [data-tab='slices']").click()
            page.locator("#source-bar [data-src='xray']").click()
            page.locator("#xray-ds").select_option("dls_i13_zn13x")
            page.wait_for_timeout(200)
            page.locator("#btn-sim-roi").click()
            page.wait_for_function("() => !document.querySelector('#btn-sim-roi').disabled", timeout=20000)
            eps_i13, tau_i13 = _read_eps_and_tau()
            assert 34.0 <= eps_i13 <= 68.0 and 1.5 <= tau_i13 <= 12.0
            assert "Carman–Kozeny" in page.locator("#analytic-table").inner_text()

            # Verify Python / HPC Reproduce Modal
            page.locator("#btn-python-modal").click()
            py_code = page.locator("#python-code-box").input_value()
            assert "import openimpala as oi" in py_code and "oi.tortuosity_all" in py_code
            page.locator("#btn-close-modal").click()

            # Verify .npy float32 upload & corrupt .npy validation
            page.locator("#source-bar [data-src='upload']").click()
            bad_npy = tmp_path / "corrupt.npy"
            bad_npy.write_bytes(b"not a valid numpy file")
            page.locator("#inp-upload-file").set_input_files(str(bad_npy))
            page.wait_for_timeout(100)
            assert "Invalid .npy" in page.locator("#upload-msg").inner_text()

            f32_arr = np.zeros((20, 24, 28), dtype=np.float32)
            f32_arr[8:12, 5:19, 5:23] = 1.5
            good_npy = tmp_path / "float32_bar.npy"
            np.save(good_npy, f32_arr)
            page.locator("#inp-upload-file").set_input_files(str(good_npy))
            page.wait_for_timeout(150)
            assert "20×24×28" in page.locator("#upload-msg").inner_text()
            page.locator("#btn-sim-upload").click()
            page.wait_for_function("() => !document.querySelector('#btn-sim-upload').disabled", timeout=15000)
            eps_up, tau_up = _read_eps_and_tau()
            assert 85.0 <= eps_up <= 95.0 and 1.03 <= tau_up <= 2.5

            assert _EMOJI_RE.search(page.evaluate("() => document.body.innerText")) is None
            assert bad_http == [], f"Unexpected HTTP >=400 responses: {bad_http}"
            assert js_errors == [], f"Static GitHub Pages JS errors: {js_errors}"
            browser.close()
    finally:
        httpd.shutdown()
