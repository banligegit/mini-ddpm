"""Verify the deployed Task 6-8 + Extension page: ONNX float32 parity across all 4 modes, live UI, patch shuffle, tabs, PDFs, and mobile layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.parse
from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="URL of the cifar-vae/latent-diffusion/ page ending in /")
    parser.add_argument("--screenshot-dir", type=Path, help="Optional directory to save desktop/mobile screenshots")
    args = parser.parse_args()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1120, "height": 960})
        page.set_default_timeout(120000)

        page_errors: list[str] = []
        failed_requests: list[str] = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on(
            "response",
            lambda r: failed_requests.append(f"{r.status} {r.url}") if r.status >= 400 else None,
        )

        resp = page.goto(args.url, wait_until="networkidle")
        assert resp and resp.ok, f"Failed to load {args.url}"
        assert page.locator("#target-class option").count() == 10
        assert page.locator("#peak-scale option").count() == 4
        assert page.locator(".four-grid canvas").count() == 4

        # Verify all visible images decoded cleanly
        for img in page.locator("img:visible").all():
            img.evaluate("el => el.decode()")

        # 1. Cross-language JS/WASM vs PyTorch FP32 fixture parity across noise, step-0 eps, and all 4 full 20-step trajectories
        parity = page.evaluate("""async () => {
          const mod = await import('./engine.js?v=task678-2');
          const models = await mod.loadModels();
          const cfg = models.config;

          async function loadF32(name) {
            const r = await fetch('./fixture/' + name + '.f32', {cache: 'no-cache'});
            if (!r.ok) throw Error('Fixture ' + name + ' HTTP ' + r.status);
            return new Float32Array(await r.arrayBuffer());
          }
          function diffStats(a, b) {
            if (a.length !== b.length) throw Error(`Length mismatch ${a.length} vs ${b.length}`);
            let max = 0, sum = 0;
            for (let i = 0; i < a.length; i++) {
              if (!Number.isFinite(a[i])) throw Error('Non-finite value at ' + i);
              const d = Math.abs(a[i] - b[i]);
              if (d > max) max = d;
              sum += d;
            }
            return {mean: sum / a.length, max};
          }

          const pyNoise = await loadF32('noise');
          const jsNoise = mod.noise1024(cfg.fixture_seed);
          const noiseDiff = diffStats(jsNoise, pyNoise);

          const batch2 = new Float32Array(2048);
          batch2.set(pyNoise, 0);
          batch2.set(pyNoise, 1024);
          const epsPair = await mod.predictBatch(models, batch2, 2, cfg.ddim_indices[0], [cfg.null_label, cfg.fixture_class]);
          const step0Uncond = diffStats(epsPair.subarray(0, 1024), await loadF32('step0-eps-uncond'));
          const step0Cond = diffStats(epsPair.subarray(1024, 2048), await loadF32('step0-eps-cond'));

          const four = await mod.sampleFourModes(models, pyNoise, cfg.fixture_class, 6.0);
          const modes = {};
          for (const key of ['s6', 'late_2to6', 'apg_x0', 'synergy']) {
            const expZ = await loadF32(key + '-z');
            const expRgb = await loadF32(key + '-rgb');
            const expRgba = mod.rgbFloatToRgbaAndStats(expRgb).rgba;
            let maxByte = 0;
            for (let i = 0; i < expRgba.length; i++) {
              const bd = Math.abs(four[key].rgba[i] - expRgba[i]);
              if (bd > maxByte) maxByte = bd;
            }
            modes[key] = {
              z: diffStats(four[key].z, expZ),
              rgb: diffStats(four[key].rgb, expRgb),
              max_byte: maxByte,
              sat_pct: Number(four[key].saturationPct.toFixed(2)),
            };
          }
          return {
            steps: cfg.steps,
            decoder_sha: cfg.decoder_checkpoint_sha256,
            noise_diff: noiseDiff,
            step0_uncond: step0Uncond,
            step0_cond: step0Cond,
            modes,
          };
        }""")

        assert parity["steps"] == 20
        assert parity["noise_diff"]["max"] == 0.0, f"JS/Python RNG diverged: {parity['noise_diff']}"
        assert parity["step0_uncond"]["max"] < 3e-4 and parity["step0_cond"]["max"] < 3e-4, parity
        for mkey, mres in parity["modes"].items():
            assert mres["z"]["max"] < 3e-4 and mres["rgb"]["max"] < 3e-4, (mkey, mres)
            assert mres["max_byte"] <= 1, (mkey, mres)

        # 2. Test real interactive UI: default preview -> live run (0, 46182) -> preset (8, 46182) -> seed repeat
        def snapshot_four() -> list[str]:
            return [
                page.locator(f"#canvas-{k}").evaluate("c => c.toDataURL()")
                for k in ("s6", "late_2to6", "apg_x0", "synergy")
            ]

        preview_urls = snapshot_four()
        assert len(set(preview_urls)) == 4, "Expected 4 distinct mode previews on load"

        page.locator("#run-btn").click()
        page.wait_for_function("document.querySelector('#lab-status').textContent.startsWith('已完成：0 · 飞机')")
        run1_urls = snapshot_four()
        assert page.locator("#lab-progress").get_attribute("value") == "20"

        # Toggle 4x4 patch shuffle on and off
        page.locator("#shuffle-btn").click()
        assert page.locator("#shuffle-btn").get_attribute("aria-pressed") == "true"
        shuffled_urls = snapshot_four()
        assert all(a != b for a, b in zip(run1_urls, shuffled_urls)), "4x4 shuffle did not alter canvases"
        page.locator("#shuffle-btn").click()
        assert snapshot_four() == run1_urls, "Toggling 4x4 shuffle off did not restore exact pixels"

        # Click preset for Ship (8, 46182)
        page.locator(".preset-btn[data-cls='8'][data-seed='46182']").click()
        page.wait_for_function("document.querySelector('#lab-status').textContent.startsWith('已完成：8 · 船')")
        ship_urls = snapshot_four()
        assert ship_urls != run1_urls

        # Re-run (0, 46182) and check bit-exact seed repeatability
        page.select_option("#target-class", "0")
        page.fill("#seed-input", "46182")
        page.locator("#run-btn").click()
        page.wait_for_function("document.querySelector('#lab-status').textContent.startsWith('已完成：0 · 飞机')")
        assert snapshot_four() == run1_urls, "Seed repeatability failed"

        # 3. Test Task 6 / Task 7 tab switcher
        page.locator("#tab-t7").click()
        assert page.locator("#panel-t7").is_visible()
        assert not page.locator("#panel-t6").is_visible()
        for img in page.locator("#panel-t7 img").all():
            img.evaluate("el => el.decode()")
        page.locator("#tab-t6").click()
        assert page.locator("#panel-t6").is_visible()

        # 4. Verify all 4 PDF report links return HTTP 200 and start with %PDF-
        pdf_checks = page.evaluate("""async () => {
          const links = Array.from(document.querySelectorAll('#reports a.report-card')).map(a => a.getAttribute('href'));
          const out = [];
          for (const href of links) {
            const r = await fetch(href, {cache: 'no-cache'});
            const buf = new Uint8Array(await r.arrayBuffer());
            const magic = String.fromCharCode(...buf.slice(0, 5));
            out.push({href, status: r.status, bytes: buf.byteLength, magic});
          }
          return out;
        }""")
        assert len(pdf_checks) == 4, pdf_checks
        for item in pdf_checks:
            assert item["status"] == 200 and item["magic"] == "%PDF-" and item["bytes"] > 50000, item

        if args.screenshot_dir:
            args.screenshot_dir.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(args.screenshot_dir / "desktop-top.png"), full_page=False)
            page.screenshot(path=str(args.screenshot_dir / "desktop-full.png"), full_page=True)

        # 5. Check 360px mobile responsive layout without horizontal overflow
        page.set_viewport_size({"width": 360, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Mobile horizontal overflow on latent-diffusion!"
        if args.screenshot_dir:
            page.screenshot(path=str(args.screenshot_dir / "mobile-360.png"), full_page=False)

        # 6. Navigate back to ../ (cifar-vae/) and verify entry link & mobile layout
        parent_url = urllib.parse.urljoin(args.url, "../")
        page.goto(parent_url, wait_until="domcontentloaded")
        assert page.locator("a[href='./latent-diffusion/']").first.is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Mobile horizontal overflow on cifar-vae!"

        assert not page_errors, f"Page JS errors: {page_errors}"
        assert not failed_requests, f"Failed HTTP requests: {failed_requests}"

        summary = {
            "url": args.url,
            "browser": browser.version,
            "js_py_noise_exact": True,
            "four_mode_parity": parity["modes"],
            "patch_shuffle_reversible": True,
            "seed_repeat": True,
            "pdfs_verified": len(pdf_checks),
            "mobile_360_clean": True,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
