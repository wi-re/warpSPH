"""Build a local image report, contact sheets, and an auditable recording inventory."""
import argparse
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _freeze_tools(root, scenes):
    tools = root / 'source/tools'
    tools.mkdir(exist_ok=True, parents=True)
    legacy_wake = ((root / 'wake-followup-provenance.json').is_file()
                   or any((root / 'runs').glob('wake*/summary.json'))
                   or any(scene['id'].startswith('wake') for scene in scenes))
    for name in ('prepare_solver_gallery.py', 'render_solver_gallery.mjs',
                 'record_solver_gallery.py', 'assemble_solver_gallery.py'):
        # A current recorder cannot reproduce the historical wake. The frozen
        # recorder, when present, already belongs to the campaign source tree.
        if legacy_wake and name == 'record_solver_gallery.py':
            continue
        destination = tools / name
        if not destination.exists() and not destination.is_symlink():
            shutil.copy2(Path(__file__).with_name(name), destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--bundle', action='store_true', help='Preserve frozen sources and refresh the verified portable ZIP')
    args = parser.parse_args()
    root = args.root.resolve()
    scenes = json.loads((root / 'scenes.json').read_text())
    scenes = [s for s in scenes if (root / 'frames' / (s['id'] + '.png')).exists()]
    receipts = []
    for s in scenes:
        p = root / 'frames' / (s['id'] + '.png')
        with Image.open(p) as image:
            assert image.size == (2400, 1600)
            image.verify()
        s['image'] = 'frames/' + p.name
        s['imageSha256'] = hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
        selected = root / s['selectedRecording']
        s['selectedRecordingSha256'] = hashlib.file_digest(selected.open('rb'), 'sha256').hexdigest()
        if s.get('sourceFrameIndex') is not None:
            with h5py.File(s['source'], 'r') as source, h5py.File(selected, 'r') as copy:
                i = s['sourceFrameIndex']
                assert source['time'][i] == copy['time'][0]
                for name in source['frames']:
                    np.testing.assert_array_equal(source['frames/' + name][i], copy['frames/' + name][0])
                for name in ('masses', 'kinds', 'UIDs'):
                    np.testing.assert_array_equal(source['particles/' + name][...], copy['particles/' + name][...])
    for path in sorted((root / 'runs').glob('*/summary.json')):
        summary = json.loads(path.read_text())
        with h5py.File(path.parent / 'trajectory.h5', 'r') as h:
            times = h['time'][...]
            assert np.all(np.diff(times) > 0)
            assert all(dataset.shape[0] == len(times) for dataset in h['frames'].values())
            curated_window = summary.get('status') == 'curated_window' and h.attrs.get('recordingClosed')
            assert (h.attrs.get('completed') or curated_window) and not summary['diverged']
            assert not summary['stopReason'] or curated_window
            n = h['frames/positions'].shape[1]
            fluid = h['particles/kinds'][...] == 0
            m = h['particles/masses'][...][fluid].astype('f8')
            max_speed, rho_min, rho_max, mean_velocity = [], [], [], []
            for i in range(len(times)):
                for name in h['frames']:
                    assert np.isfinite(h['frames/' + name][i]).all(), (path, name, i)
                rho = h['frames/densities'][i][fluid]
                assert np.all(rho > 0)
                rho_min.append(float(rho.min()))
                rho_max.append(float(rho.max()))
                max_speed.append(float(np.linalg.norm(h['frames/velocities'][i][fluid], axis=1).max()))
                if path.parent.name.startswith('wake-periodic'):
                    velocity = h['frames/velocities'][i][fluid].astype('f8')
                    mean_velocity.append((m[:, None] * velocity).sum(axis=0) / m.sum())
            row = dict(name=path.parent.name, summary=summary, particles=n, fluidParticles=int(fluid.sum()),
                       frames=len(times), firstTime=float(times[0]), lastTime=float(times[-1]),
                       meanMsPerStep=1000 * summary['wallSeconds'] / summary['steps'] if summary['steps'] else None,
                       totalFluidMass=float(m.sum()), minDensity=min(rho_min), maxDensity=max(rho_max),
                       maxSpeed=max(max_speed), finiteFramesVerified=len(times),
                       recording=str((path.parent / 'trajectory.h5').relative_to(root)),
                       remote=json.loads((path.parent / 'remote.json').read_text()))
            row['recordingSha256'] = hashlib.file_digest((path.parent / 'trajectory.h5').open('rb'), 'sha256').hexdigest()
            if path.parent.name.startswith('wake-periodic'):
                config_path = next((path.parent / 'preview').rglob('config.json'))
                config = json.loads(config_path.read_text())
                assert config['config']['domain']['periodic'] == [True, True]
                assert config['config']['domain']['max'] == [24.0, 12.0]
                assert config['schemeConfig']['boundaryConditions'] == []
                assert not config['schemeConfig']['gravityConfig']['active']
                assert config['schemeConfig'].get('bodyForce') is None
                row['boundaryAudit'] = dict(config=str(config_path.relative_to(root)),
                                           periodic=[True, True], pinnedBands=0, forcing=False)
                row['bulkVelocityFirstLast'] = [v.tolist() for v in (mean_velocity[0], mean_velocity[-1])]
                row['bulkReynoldsNumberFirstLast'] = [float(100 * np.linalg.norm(v))
                                                     for v in (mean_velocity[0], mean_velocity[-1])]
                row['bulkAdvectedDistance'] = float(np.trapezoid(np.asarray(mean_velocity)[:, 0], times))
            if 'totalEnergy' in h['diagnostics']:
                energy = h['diagnostics/totalEnergy'][...]
                row['relativeEnergyDrift'] = float((energy[-1] - energy[0]) / energy[0])
            kinetic = h['diagnostics/kineticEnergy'][...]
            row['kineticEnergyFirstLast'] = [float(kinetic[0]), float(kinetic[-1])]
            receipts.append(row)
    manifest = dict(date='2026-11-03', renderer='warpSPHRemote ParticleRenderer (WebGL2)',
                    renderSize=[2400, 1600], recordings=receipts, scenes=scenes,
                    notes=[
                        'All particles at saved times; no interpolated physics, particle decimation or reconstructed surfaces.',
                        'Rendering uses float32 GPU attributes; original recorded numerical precision is retained in source files.',
                        'Lobovsky: October 30 original-IC ACSPH experiments, not newly run or promoted defaults; 320000 fluid and 32176 wall particles in each raw snapshot. Remote counts also included ghosts.',
                        'The fixed dam-break camera crops unused upper tank space. Every fluid particle in the selected snapshots remains within the view; the full tank and original coordinates remain in the HDF5 files.',
                        'Triple point: full periodic 14x6 simulation; displayed physical quadrant x=[0,7], y=[0,3]. Particle count labels refer to the full recording.',
                        'Colour ranges are fixed within each case; out-of-range fractions are printed. Colours are not comparable between unrelated cases.',
                        'New recordings begin after the first accepted step and use actual saved simulation times, approximately every 0.05 time units (0.5 for the cylinder wake).',
                        'Higher-resolution sloshing and random flow scale the reference timestep inversely with nx. Reported wall/step includes diagnostics, recording and preview rendering.',
                        'This is a qualitative visual collection. It does not establish convergence, pressure accuracy or turbulence-spectrum accuracy.',
                        'Sloshing is a deliberately stopped 4.85-second recording window. Its original seven-second benchmark endpoint was not reached; measured step cost grew from about 7 to 126 ms. Its writer was closed cleanly and all retained frames are audited.',
                        'Earlier missing-input initialization and command-session-interrupted sloshing attempts remain in clearly named evidence folders and are excluded from the gallery.',
                        'Decaying turbulence denotes the unforced two-dimensional randomFlow case, not driven compressible turbulence.',
                        'Decaying-turbulence and cylinder-wake overlays are instantaneous streamlines of the recorded velocity, using Remote\'s native Shepard-normalized Wendland2 SPH grid reconstruction and midpoint integration. They are not time-integrated particle paths; coverage masks stop lines in unsupported regions.',
                        'Cylinder wake: a fresh 24D by 12D box, fully periodic on both axes, with no pinned velocity bands or forcing. The fluid starts at U=1 around a fixed D=1 cylinder (32 particle spacings across D), initial nominal Re=100. Bulk flow and instantaneous Reynolds number may decay under cylinder drag. Periodic images and eventual wake recirculation remain part of this setup.',
                        'The cylinder disc is the exact analytic case geometry (centre 6,6; radius 0.5); it is a reference overlay. Its camera shows x=[4,24], y=[1,11]; full-domain particles are retained in HDF5.',
                        'The earlier constrained pinned-frame wake attempt was stopped on user direction and retained under attempts/; it is excluded from the gallery.',
                        'The periodic wake is a curated 73-frame window through t≈36, with developing alternating vortices visible by t=35. Its arbitrary t=60 capture target was intentionally not completed after rising step cost. Source wall/step is reported approximately from the last observed safe boundary; the exact final accepted step count is unavailable after interruption.',
                    ])
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 36)
    small = ImageFont.truetype(font_path, 23)

    def sheet(name, ids, title, cols=3, presentation=False, light=False):
        frame_dir = root / ('frames-light' if light else 'frames')
        ids = [i for i in ids if (frame_dir / (i + '.png')).exists()]
        if not ids:
            return
        w, h, gap, top = 1000, 667, 18, 125
        rows = (len(ids) + cols - 1) // cols
        primary = '#17212b' if light else '#f0f5fa'
        secondary = '#506174' if light else '#a7b9c9'
        legend = '#37465a' if light else '#c9d6e1'
        out = Image.new('RGB', (cols * w + (cols + 1) * gap, top + rows * (h + gap)), '#ffffff' if light else '#101923')
        draw = ImageDraw.Draw(out)
        draw.text((gap, 22), title,
                  font=ImageFont.truetype(font_path, 46) if presentation else font,
                  fill=primary)
        draw.text((gap, 76),
                  'Examples of free-surface, compressible and vortical flows' if presentation else
                  'warpSPHRemote particle rendering · velocity / density · full-resolution PNGs available separately',
                  font=small, fill=secondary)
        scene_by_id = {s['id']: s for s in scenes}
        caption_font = ImageFont.truetype(font_path, 27)
        legend_font = ImageFont.truetype(font_path, 20)
        for j, key in enumerate(ids):
            with Image.open(frame_dir / (key + '.png')) as image:
                x, y = gap + (j % cols) * (w + gap), top + (j // cols) * (h + gap)
                if presentation:
                    scene = scene_by_id[key]
                    draw.text((x + 12, y), scene['title'], font=font, fill=primary)
                    density = scene['field'] == 'densities'
                    caption = ('Compressible flow · density' if density else
                               'Vortical flow · velocity and streamlines' if scene.get('streamlines') else
                               'Free-surface flow · velocity magnitude')
                    draw.text((x + 12, y + 45), caption, font=caption_font, fill=secondary)
                    # Reuse the unchanged scientific rendering; omit dated headers
                    # and internal audit footers from the presentation overview.
                    out.paste(image.convert('RGB').crop((0, 135, 2400, 1455)).resize(
                        (w, 550), Image.Resampling.LANCZOS), (x, y + 85))
                    label = ('Density ρ · logarithmic scale' if scene['normalization'] == 'log' else
                             'Density ρ · stored units') if density else 'Speed |v| · ' + (
                        'stored units' if key.startswith(('random', 'wake')) else 'm/s')
                    draw.text((x + 12, y + 642), label, font=legend_font, fill=legend)
                    out.paste(image.convert('RGB').crop((1160, 1495, 2260, 1515)).resize(
                        (430, 12), Image.Resampling.LANCZOS), (x + 550, y + 643))
                    for value, px, anchor in ((scene['limits'][0], x + 550, 'la'),
                                              (scene['limits'][1], x + 980, 'ra')):
                        draw.text((px, y + 657), str(value), font=legend_font,
                                  fill=legend, anchor=anchor)
                else:
                    out.paste(image.convert('RGB').resize((w, h), Image.Resampling.LANCZOS), (x, y))
        out.save(root / name)
    triple_hero = 'triple-256-5.00' if any(s['id'] == 'triple-256-5.00' for s in scenes) else 'triple-128-5.00'
    sheet('overview.png', ['dam-00-michel-baseline-1.15', triple_hero, 'khh-512-2.50',
                           'wake-periodic-768-35.00', 'sloshing-400-3.50', 'random-256-1.00'],
          'Fluid simulation with warpSPH', presentation=True)
    overview_ids = ['dam-00-michel-baseline-1.15', triple_hero, 'khh-512-2.50',
                    'wake-periodic-768-35.00', 'sloshing-400-3.50', 'random-256-1.00']
    if all((root / 'frames-light' / (key + '.png')).exists() for key in overview_ids):
        sheet('overview-light.png', overview_ids, 'Fluid simulation with warpSPH', presentation=True, light=True)
    sheet('dambreak-comparison.png', [s['id'] for s in scenes if s['id'].startswith('dam-')],
          'Lobovsky dam break · same clocks, camera and velocity range')
    rows = []
    for r in receipts:
        summary = r['summary']
        rows.append('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in
                    [r['name'], f"{r['fluidParticles']:,}", r['frames'], f"{r['lastTime']:.4f}",
                     f"{summary['wallSeconds']:.1f} s", f"{r['meanMsPerStep']:.2f} ms" if r['meanMsPerStep'] is not None else
                     f"≈{summary['observedMeanMsPerStep']:.2f} ms" if summary.get('observedMeanMsPerStep') else '—',
                     'finite; curated window' if summary.get('status') == 'curated_window' else 'finite; completed']) + '</tr>')
    cards = []
    for s in scenes:
        image = html.escape(s['image'])
        selected = html.escape(s['selectedRecording'])
        cards.append(f'<article><a href="{image}"><img loading="lazy" src="{image}"></a><p>{html.escape(s["title"])} · t={s["time"]:.6f} · <a href="{selected}">Exact frame HDF5</a></p><details><summary>Frame provenance</summary><pre>{html.escape(json.dumps({k:v for k,v in s.items() if k != "arrays"}, indent=2))}</pre></details></article>')
    notes = ''.join('<li>' + html.escape(note) + '</li>' for note in manifest['notes'])
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>warpSPH solver output collection — 3 November 2026</title>
<style>body{{margin:36px auto;max-width:1600px;padding:0 25px;background:#101923;color:#dce6ef;font:17px/1.5 system-ui}}h1{{font-size:36px}}a{{color:#6dd7d0}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:20px}}img{{width:100%;height:auto}}article{{background:#172330;padding:12px;border:1px solid #314354;border-radius:10px}}p{{margin:5px 0}}pre{{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #314354}}li{{margin:8px 0}}</style>
<h1>warpSPH · Solver output collection</h1><p>3 November 2026 · Recent high-resolution dam breaks and five new GPU recordings, including a bounded sloshing window and a wide periodic cylinder wake. Turbulence and wake views include instantaneous streamlines.</p>
<p><a href="overview.png">Overview contact sheet</a> · <a href="overview-light.png">White-background overview</a> · <a href="dambreak-comparison.png">Three-way dam-break comparison</a> · <a href="manifest.json">Exact sources, frame times and checks</a></p>
<table><tr><th>Fresh recording</th><th>Fluid particles</th><th>Frames</th><th>Final time</th><th>Wall time</th><th>Wall / step</th><th>Checks</th></tr>{''.join(rows)}</table>
<ul>{notes}</ul><div class="cards">{''.join(cards)}</div></html>'''
    (root / 'index.html').write_text(document)
    if args.bundle:
        _freeze_tools(root, scenes)
        sources = sorted(p for p in (root / 'source').rglob('*')
                         if p.is_file() and '__pycache__' not in p.parts)
        hashes = {str(p.relative_to(root / 'source')):
                  hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in sources}
        (root / 'source-sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
        names = ('index.html', 'overview.png', 'overview-light.png', 'dambreak-comparison.png', 'manifest.json',
                 'render-receipt.json', 'render-receipt-light.json', 'provenance.json', 'source-sha256.json', 'campaign.json',
                 'curation-decision.json', 'followup-decision.json', 'followup-validation.json', 'wake-followup-provenance.json', 'wake-observed-status.json',
                 'BUNDLE_README.txt', 'reproduce.txt', 'scenes.json')
        files = [root / name for name in names if (root / name).exists()]
        files += sorted((root / 'frames').glob('*.png'))
        files += sorted((root / 'frames-light').glob('*.png'))
        files += sorted((root / 'selected').glob('*.h5'))
        files += sorted((root / 'runs').glob('*/*.json'))
        files += sorted((root / 'runs').glob('*/preview/*/config.json'))
        files += sources
        bundle = root / 'solver-output-gallery.zip'
        with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for path in files:
                z.write(path, str(path.relative_to(root)))
        with zipfile.ZipFile(bundle) as z:
            assert z.testzip() is None
        checksum = hashlib.file_digest(bundle.open('rb'), 'sha256').hexdigest()
        (root / 'bundle-sha256.txt').write_text(checksum + '  ' + bundle.name + '\n')
        print(json.dumps(dict(bundle=str(bundle), bytes=bundle.stat().st_size, sha256=checksum)))
    print(json.dumps(dict(scenes=len(scenes), auditedRecordings=len(receipts), root=str(root))))


if __name__ == '__main__':
    main()
