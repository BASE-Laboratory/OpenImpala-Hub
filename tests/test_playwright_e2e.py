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
                browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--disable-gpu"])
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
    """Serve modular `docs_site/` (`v0.6.3`) over HTTP and verify VRFB/Li-ion locking, Compare, Validation, Real XCT segmentation, and links."""
    playwright = pytest.importorskip("playwright.sync_api")
    import numpy as np

    docs_dir = Path(__file__).resolve().parents[1] / "docs_site"
    assert (docs_dir / "data" / "openimpala_ceramic_100.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "dls_i12_451kpa.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "nmc_cathode_nanoct.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "gdl_carbon_paper.ome.zarr" / "0" / ".zarray").is_file()
    assert (docs_dir / "data" / "dls_i13_zn13x_capillary.ome.zarr" / "0" / ".zarray").is_file()
    assert not (docs_dir / "data" / "nlm25_dendritic_xct.ome.zarr").exists()
    assert not (docs_dir / "data" / "dls_i12_238kpa.ome.zarr").exists()
    assert not (docs_dir / "data" / "dls_i12_felt_451kpa.ome.zarr").exists()

    port = _free_port()
    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        with playwright.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--disable-gpu"])
            except Exception as exc:
                pytest.skip(f"Headless Chromium binary unavailable on runner: {exc}")

            page = browser.new_page(viewport={"width": 1440, "height": 920})
            js_errors: list[str] = []
            bad_http: list[tuple[int, str]] = []
            page.on("pageerror", lambda err: js_errors.append(str(err)))
            page.on("response", lambda r: bad_http.append((r.status, r.url)) if r.status >= 400 else None)

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.wait_for_function(
                "() => document.querySelector('#results-table')?.innerText.includes('Tortuosity factor')",
                timeout=20000,
            )
            assert page.evaluate("fetch('./favicon.ico').then(r => r.status)") == 200
            assert page.locator(".hub-brand").get_attribute("href") == "https://beamline.science/"
            assert "Hub 0.7.2 · OpenImpala 5.4.0" in page.locator("aside").inner_text()
            # Strict lazy 3D tab gate (MSc Ch. 8.3): zero 3D renders on Explore boot!
            assert page.evaluate("window.__oiState.render3dCalls") == 0

            # Verify VRFB default boot has zero Li-ion C-rate / GPa / BPX labels (including in SMS mechanics card!)
            page.wait_for_function(
                "() => document.querySelector('#mechanics-table')?.innerText.includes('Relative network stiffness')",
                timeout=20000,
            )
            mech_felt_txt = page.locator("#mechanics-table").inner_text()
            assert "MPa" in mech_felt_txt and "GPa" not in mech_felt_txt
            ana_txt = page.locator("#analytic-table").inner_text()
            assert "Ω·cm²" in ana_txt and "GPa" not in ana_txt and "fast-charge" not in ana_txt.lower()
            assert page.locator("#btn-export-json").inner_text() == "Export metrics (.json)"

            # Verify 2D SMS von Mises stress layer renders cleanly
            page.locator("[data-layer='stress']").click()
            non_black_stress = page.evaluate(
                """() => {
                    const c = document.getElementById('slice-canvas');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let lit = 0;
                    for (let i = 0; i < d.length; i += 16) {
                        if (d[i] + d[i+1] + d[i+2] > 30) lit++;
                    }
                    return lit / (d.length / 16);
                }"""
            )
            assert non_black_stress > 0.08
            page.locator("[data-layer='flux']").click()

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
            assert non_black > 0.30

            def _read_eps_and_tau() -> tuple[float, float]:
                return tuple(
                    page.evaluate(
                        """() => {
                            const rows = Array.from(document.querySelectorAll('#results-table tr'));
                            const er = rows.find(el => el.innerText.includes('Porosity (ε)'));
                            const tr = rows.find(el => el.innerText.includes('Tortuosity factor, through-plane'));
                            const eps = parseFloat(er?.querySelector('.metric-val')?.innerText || '0');
                            const tau = parseFloat(tr?.querySelector('.metric-val')?.innerText || '99');
                            return [eps, tau];
                        }"""
                    )
                )

            eps_195, tau_195 = _read_eps_and_tau()
            assert 70.0 <= eps_195 <= 84.0 and 1.2 <= tau_195 <= 1.6

            # Click Compare: lazy reference solver populates 45 & 451 kPa so Compare shows TWO DISTINCT runs!
            page.locator("#top-nav [data-tab='compare']").click()
            page.wait_for_function("() => document.querySelectorAll('#cmp-left-tp option').length >= 3", timeout=20000)
            left_val = page.locator("#cmp-left-tp").input_value()
            right_val = page.locator("#cmp-right-tp").input_value()
            assert left_val != right_val, f"Compare opened with identical runs: {left_val} vs {right_val}"

            # Verify monotonic compression trend across 45 -> 195 -> 451 kPa
            page.locator("#top-nav [data-tab='explore']").click()
            page.locator("[data-kpa-pill='45']").click()
            page.wait_for_function("() => !document.querySelector('[data-kpa-pill=\"45\"]').disabled", timeout=15000)
            eps_45, tau_45 = _read_eps_and_tau()

            page.locator("[data-kpa-pill='451']").click()
            page.wait_for_function("() => !document.querySelector('[data-kpa-pill=\"451\"]').disabled", timeout=15000)
            eps_451, tau_451 = _read_eps_and_tau()
            assert eps_45 > eps_195 > eps_451
            assert tau_45 < tau_195 < tau_451

            # Switch to Li-ion cathode: verify BPX button, 4C rate capability, AND SMS GPa modulus activate cleanly
            page.locator("#gen-kind").select_option("cathode")
            page.wait_for_function("() => document.querySelector('#sample-subtitle')?.innerText.includes('Cathode')", timeout=20000)
            assert page.locator("#btn-export-json").inner_text() == "Export BPX (.json)"
            ana_cat_txt = page.locator("#analytic-table").inner_text()
            assert "Accessible capacity at 4C" in ana_cat_txt and "NaN" not in ana_cat_txt
            page.wait_for_function(
                "() => document.querySelector('#mechanics-table')?.innerText.includes('GPa')",
                timeout=20000,
            )
            assert "NaN" not in page.locator("#mechanics-table").inner_text()
            # Still zero 3D renders before user opens 3D tab!
            assert page.evaluate("window.__oiState.render3dCalls") == 0

            # Verify Validation suite: 5 cards including parallel_channels, DLS I12, and SMS analytical elasticity
            page.locator("#top-nav [data-tab='validation']").click()
            assert page.locator("#guide-cards .guide-card").count() == 5
            page.locator("button[data-preset='parallel_channels']").click()
            page.wait_for_function("() => document.querySelector('#guide-cards')?.innerText.includes('PASS')", timeout=15000)
            eps_par, tau_par = _read_eps_and_tau()
            assert eps_par == pytest.approx(50.0, abs=0.2)
            assert tau_par == pytest.approx(1.000, abs=0.005)

            page.locator("button[data-preset='sms_mechanics']").click()
            page.wait_for_function(
                "() => document.querySelector('#guide-cards')?.innerText.includes('Columns E_eff/E_0')",
                timeout=20000,
            )

            page.locator("button[data-preset='i12_xct']").click()
            page.wait_for_function(
                "() => document.querySelector('#sample-subtitle')?.innerText.includes('2.60 µm/px')",
                timeout=20000,
            )
            eps_i12, tau_i12 = _read_eps_and_tau()
            assert 61.5 <= eps_i12 <= 70.0 and 1.55 <= tau_i12 <= 1.88
            assert "disconnected" not in page.locator("#results-table").inner_text()

            # Verify v0.7.1 3D Workbench: Surface vs Full volume, Threshold & tau(T), Full 3D flux field & Field+lines, Clusters & Stress
            page.locator("#top-nav [data-tab='view3d']").click()
            page.wait_for_function("() => window.__oiState.render3dCalls >= 1", timeout=20000)
            assert not page.locator("#card-3d-threshold").evaluate("el => el.classList.contains('hidden')")
            assert page.locator("#wrap-3d-vol-style").evaluate("el => el.classList.contains('hidden')")

            # Toggle Full volume in Threshold mode (Thresholded -> Full X-ray -> MIP -> back to Surface)
            page.locator("[data-repr3d='volume']").click()
            assert not page.locator("#wrap-3d-vol-style").evaluate("el => el.classList.contains('hidden')")
            assert "GPU 3D ray-cast" in page.locator("#cap-3d-right").inner_text()
            page.locator("[data-volstyle='mip']").click()
            page.locator("[data-volstyle='xray']").click()
            page.locator("[data-repr3d='surface']").click()
            assert page.locator("#wrap-3d-vol-style").evaluate("el => el.classList.contains('hidden')")

            page.locator("#btn-sweep-tau-band").click()
            page.wait_for_function(
                "() => !document.querySelector('#btn-sweep-tau-band').disabled && document.querySelector('#tau-band-summary')?.innerText.includes('spread across')",
                timeout=25000,
            )

            page.locator("[data-mode3d='flux']").click()
            assert not page.locator("#card-3d-flux").evaluate("el => el.classList.contains('hidden')")
            assert page.locator("#wrap-3d-flux-cutoff").evaluate("el => el.classList.contains('hidden')")

            # Switch to Full flux field and Field + lines
            page.locator("[data-fluxdisp='field']").click()
            assert not page.locator("#wrap-3d-flux-cutoff").evaluate("el => el.classList.contains('hidden')")
            assert "GPU 3D ray-cast" in page.locator("#cap-3d-right").inner_text()
            page.locator("#inp-3d-flux-cutoff").fill("28")
            page.locator("#inp-3d-flux-cutoff").dispatch_event("input")
            assert page.locator("#val-3d-flux-cutoff").inner_text() == "28%"

            page.locator("[data-fluxdisp='both']").click()
            assert "streamlines" in page.locator("#cap-3d-right").inner_text()

            page.locator("#inp-3d-ghost").fill("30")
            page.locator("#inp-3d-ghost").dispatch_event("input")
            assert page.locator("#val-3d-ghost").inner_text() == "30%"

            page.locator("[data-mode3d='pores']").click()
            page.wait_for_function(
                "() => document.querySelector('#cluster-3d-table')?.innerText.includes('Boundary-truncated')",
                timeout=15000,
            )

            page.locator("[data-mode3d='stress']").click()
            page.wait_for_function(
                "() => document.querySelector('#cap-3d-left')?.innerText.includes('von Mises stress')",
                timeout=20000,
            )

            page.locator("#inp-clip-x1").fill("75")
            page.locator("#inp-clip-x1").dispatch_event("input")
            assert page.locator("#val-clip-x").inner_text() == "0–75%"
            page.locator("#btn-reset-cuts").click()
            assert page.locator("#val-clip-x").inner_text() == "0–100%"

            page.set_viewport_size({"width": 3440, "height": 1440})
            page.wait_for_timeout(120)
            uw = page.evaluate(
                """() => {
                    const st = document.querySelector('main.hub-stage').getBoundingClientRect();
                    const c3 = document.getElementById('canvas-3d');
                    const r3 = c3.getBoundingClientRect();
                    return {
                        stageW: st.width,
                        stageLeft: st.left,
                        cssAspect: r3.width / r3.height,
                        bufAspect: c3.width / c3.height
                    };
                }"""
            )
            assert uw["stageW"] <= 1650 and uw["stageLeft"] > 800
            assert abs(uw["cssAspect"] - uw["bufAspect"]) < 0.05
            page.set_viewport_size({"width": 1440, "height": 920})

            # Verify Cell performance & Plan experiments tabs
            page.locator("#top-nav [data-tab='performance']").click()
            assert "breakdown" in page.locator("#pores-ov-heading").inner_text().lower()
            page.locator("#top-nav [data-tab='plan']").click()
            assert "Ω·cm²" in page.locator("#plan-banner").inner_text()

            # Verify Getting started (zero raw backticks!), Cite & Credits (Peter Soar, Ali Humza Butt, Calum Green, zero Sharif), and Python 5.4.0 modal + Ecosystem footer
            page.locator("#btn-open-quickstart").click()
            qs_txt = page.locator("#quickstart-modal").inner_text()
            assert "`" not in qs_txt and "SGS-PCG" in qs_txt
            page.locator("#btn-close-quickstart").click()

            footer_txt = page.locator("footer.hub-footer").inner_text()
            assert "GitHub (OpenImpala)" in footer_txt and "GitHub (Hub)" in footer_txt
            for expected_name in ("Peter Soar", "Ali Humza Butt", "Asif Ali", "Calum Green"):
                assert expected_name in footer_txt
            assert "Sharif" not in footer_txt

            page.locator("#btn-cite-modal").click()
            cite_bib = page.locator("#cite-bibtex-box").input_value()
            cite_txt = page.locator("#cite-modal").inner_text()
            assert "10.1016/j.softx.2021.100729" in cite_bib and "Soar2026SMS" in cite_bib
            for expected_name in ("Peter Soar", "Ali Humza Butt", "Asif Ali", "Calum Green"):
                assert expected_name in cite_txt
            assert "Sharif" not in cite_txt
            page.locator("#btn-close-cite").click()

            page.locator("#btn-python-modal").click()
            py_code = page.locator("#python-code-box").input_value()
            assert "with oi.Session():" in py_code and "read_tiff_stack" not in py_code
            assert "OpenImpala 5.4.0" in py_code and "OpenImpala 5.2" not in py_code
            page.locator("#btn-close-modal").click()

            # Verify Real XCT live segmentation preview (accurate native subtitle!) & 3-phase NMC Cathode Nano-CT solve stays on XY slice!
            page.locator("#top-nav [data-tab='explore']").click()
            page.locator("#source-bar [data-src='xray']").click()
            page.locator("#xray-ds").select_option("nmc_cathode_nanoct")
            page.wait_for_function(
                "() => document.querySelector('#val-xray-seg-thr')?.innerText.includes('[') && document.querySelector('#slice-cap-left')?.innerText.includes('NMC Cathode') && document.querySelector('#sample-subtitle')?.innerText.includes('0.26 µm/px [Raw X-ray CT')",
                timeout=15000,
            )
            page.locator("#btn-sim-roi").click()
            page.wait_for_function(
                "() => !document.querySelector('#btn-sim-roi').disabled && document.querySelector('#results-table')?.innerText.includes('binder;') && document.querySelector('#slice-cap-left')?.innerText.includes('XY slice')",
                timeout=25000,
            )
            eps_nmc, tau_nmc = _read_eps_and_tau()
            assert 22.0 <= eps_nmc <= 42.0 and 1.4 <= tau_nmc <= 4.8

            # Verify .npy float32 upload
            page.locator("#source-bar [data-src='upload']").click()
            f32_arr = np.zeros((20, 24, 28), dtype=np.float32)
            f32_arr[8:12, 5:19, 5:23] = 1.5
            good_npy = tmp_path / "float32_bar.npy"
            np.save(good_npy, f32_arr)
            page.locator("#inp-upload-file").set_input_files(str(good_npy))
            page.wait_for_timeout(150)
            page.locator("#btn-sim-upload").click()
            page.wait_for_function("() => !document.querySelector('#btn-sim-upload').disabled", timeout=15000)

            assert _EMOJI_RE.search(page.evaluate("() => document.body.innerText")) is None
            assert bad_http == [], f"Unexpected HTTP >=400 responses: {bad_http}"
            assert js_errors == [], f"Static GitHub Pages JS errors: {js_errors}"
            browser.close()
    finally:
        httpd.shutdown()
