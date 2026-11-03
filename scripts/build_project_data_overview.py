"""Compose student-project stream overviews from published figures and real measurements."""
from pathlib import Path
import hashlib
import html
import json
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1] / 'results/student_project_data_2026-11-03'
ASSETS = ROOT / 'assets'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
THEMES = {'dark': dict(bg='#101923', ink='#f0f5fa', muted='#a7b9c9', line='#314354', accent='#6dd7d0'),
          'light': dict(bg='#ffffff', ink='#17212b', muted='#506174', line='#d7e0e7', accent='#006f86')}


def font(size):
    return ImageFont.truetype(FONT, size)


def text(draw, xy, value, size, color):
    draw.text(xy, value, font=font(size), fill=color)


def place(out, image, box, background):
    image = ImageOps.contain(image.convert('RGBA'), (box[2], box[3]), Image.Resampling.LANCZOS)
    flat = Image.new('RGBA', image.size, background)
    flat.alpha_composite(image)
    out.paste(flat.convert('RGB'), (box[0] + (box[2] - image.width) // 2,
                                   box[1] + (box[3] - image.height) // 2))


def public_datasets():
    drive = Image.open(ASSETS / 'drivaernet-cfd.gif')
    drive.seek(3)
    drive.convert('RGB').save(ASSETS / 'drivaernet-pressure.png')
    wing = Image.open(ASSETS / 'cf-18deg-lhcgeoms.png').crop((0, 125, 2768, 1370))
    wing.save(ASSETS / 'hilift-skin-friction.png')
    cards = [
        dict(title='EAGLE', subtitle='Unsteady 2D UAV airflow', image='eagle-flow.png',
             imageCaption='Velocity field on a moving triangular mesh', count='1,184 simulations',
             lines=['Velocity and pressure sequences', 'Varying terrain and moving flow sources'],
             credit='Janny et al. · EAGLE', url='https://eagle-dataset.github.io/'),
        dict(title='DrivAerNet', subtitle='3D automotive aerodynamics', image='drivaernet-pressure.png',
             imageCaption='Surface-pressure visualizations', count='4,000 parametric car designs',
             lines=['Geometry, flow fields and surface data', 'Drag, lift and moment coefficients'],
             credit='Elrefaie, Dai & Ahmed · DrivAerNet',
             url='https://github.com/Mohamedelrefaie/DrivAerNet/tree/main/DrivAerNet_v1'),
        dict(title='HiLiftAeroML', subtitle='3D high-lift aircraft aerodynamics', image='hilift-skin-friction.png',
             imageCaption='Skin friction and separated-flow regions', count='1,800 cases · 180 aircraft variants',
             lines=['Time-averaged surface and volume fields', 'Geometry, forces and moments'],
             credit='Ashton et al. · HiLiftAeroML · CC BY 4.0', url='https://caemldatasets.org/hiliftaeroml/'),
    ]
    for theme, c in THEMES.items():
        out = Image.new('RGB', (3072, 1100), c['bg']); draw = ImageDraw.Draw(out)
        text(draw, (24, 20), 'Large public simulation datasets', 46, c['ink'])
        text(draw, (24, 83), 'Three datasets for learning flow dynamics and aerodynamic responses', 27, c['muted'])
        for i, card in enumerate(cards):
            x = 24 + i * 1018
            if i: draw.line((x - 12, 153, x - 12, 1058), fill=c['line'], width=1)
            text(draw, (x + 8, 150), card['title'], 40, c['ink'])
            text(draw, (x + 8, 205), card['subtitle'], 27, c['muted'])
            place(out, Image.open(ASSETS / card['image']), (x, 255, 988, 540), c['bg'])
            text(draw, (x + 8, 807), card['imageCaption'], 23, c['muted'])
            text(draw, (x + 8, 865), card['count'], 31, c['ink'])
            for j, line in enumerate(card['lines']):
                text(draw, (x + 8, 920 + 41 * j), line, 27, c['muted'])
            text(draw, (x + 8, 1031), card['credit'], 20, c['muted'])
        out.save(ROOT / f'public-datasets-{theme}.png', dpi=(300, 300))
    return cards


def experimental():
    sys.path.insert(0, '/home/lu26029/dev/projectData')
    from ewdataset.io import get_run, load_mic_layout
    from ewdataset.processing import voltage_to_pressure, welch_psd, spl_db, windscreen_correct_spl
    from ewdataset.config import FS_MIC
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source = Path('/home/lu26029/dev/projectData/RawData/4b-eVTOLUTION-9800RPM-U7-zD05-dD02-run1.mat')
    rf = get_run(source)
    pressure = voltage_to_pressure(rf.mics(0), load_mic_layout().sensitivity(0)).reshape(-1)
    rf.close()
    assert len(pressure) == 1024000 and np.isfinite(pressure).all()
    f, pxx = welch_psd(pressure, FS_MIC)
    spectrum = windscreen_correct_spl(spl_db(pxx), f)
    np.savez_compressed(ASSETS / 'experimental-plot-data.npz', frequency=f, spectrum=spectrum,
                        waveform=pressure[:1024], sampleRate=FS_MIC)
    for theme, c in THEMES.items():
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                             'text.color': c['ink'], 'axes.labelcolor': c['ink'],
                             'xtick.color': c['muted'], 'ytick.color': c['muted'],
                             'axes.edgecolor': c['muted'], 'figure.facecolor': c['bg'], 'axes.facecolor': c['bg']})
        fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.1), dpi=160)
        axes[0].plot(np.arange(1024) / FS_MIC * 1000, pressure[:1024], lw=1, color=c['accent'])
        axes[0].set(xlabel='Time [ms]', ylabel='Pressure [Pa]', title='Measured pressure signal', xlim=(0, 20))
        mask = (f >= 100) & (f <= 4000)
        axes[1].plot(f[mask] / 1000, spectrum[mask], lw=1, color=c['accent'])
        axes[1].set(xlabel='Frequency [kHz]', ylabel='Spectral level [dB/Hz]', title='Acoustic spectrum', xlim=(0, 4))
        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=.2, color=c['muted'])
        fig.tight_layout(pad=1.5, h_pad=2.2)
        chart = ASSETS / f'experimental-charts-{theme}.png'; fig.savefig(chart, facecolor=c['bg']); plt.close(fig)
        out = Image.new('RGB', (2048, 1400), c['bg']); draw = ImageDraw.Draw(out)
        text(draw, (30, 22), 'Experimental aeroacoustics', 46, c['ink'])
        text(draw, (30, 86), 'Propeller–wing interaction · wind-tunnel measurements', 27, c['muted'])
        place(out, Image.open(ASSETS / 'experimental-setup.png'), (28, 155, 980, 1165), c['bg'])
        text(draw, (1050, 164), '45 experimental runs · 15 conditions', 31, c['ink'])
        text(draw, (1050, 217), 'Up to 56 microphones · 51.2 kHz', 27, c['muted'])
        text(draw, (1050, 258), 'Acoustic signals, loads and wing pressures', 27, c['muted'])
        place(out, Image.open(chart), (1030, 330, 980, 905), c['bg'])
        text(draw, (1050, 1257), 'Example: 7 m/s · microphone 1 · 9,800 rpm', 23, c['muted'])
        text(draw, (1050, 1298), 'Spectrum referenced to (20 µPa)²/Hz', 23, c['muted'])
        text(draw, (30, 1353), 'Experimental setup: supplied photograph · plots: local propeller–wing measurements', 22, c['muted'])
        out.save(ROOT / f'experimental-data-{theme}.png', dpi=(300, 300))
    return dict(source=str(source), microphone=1, fs=FS_MIC, samples=len(pressure),
                sensitivitySource='/home/lu26029/dev/projectData/Microphones-WTonExp.xlsx',
                processing='Scalar V/Pa calibration; mean-removed Hann Welch PSD, 1 Hz bins, 50% overlap; top-arc windscreen correction.',
                pressureWindow='first 1024 samples; 20 ms', spectrumReference='(20 µPa)^2/Hz',
                sourceSha256=hashlib.file_digest(source.open('rb'), 'sha256').hexdigest())


def main():
    cards = public_datasets(); measurement = experimental()
    solver = ROOT.parent / 'solver_gallery_2026-11-03'
    for theme in THEMES:
        shutil.copy2(solver / ('overview-light.png' if theme == 'light' else 'overview.png'), ROOT / f'sph-data-{theme}.png')
    provenance = dict(publicDatasets=cards, experimental=measurement,
                      images='Published dataset visualization frames, supplied setup photograph and plots of real local measurements; no generated scientific imagery.',
                      eagleSelection='Official triangular.mp4 visualization, video frame at 12 s; spatial view preserved.',
                      drivaernetSelection='Original V1 CFD presentation GIF, frame 3; six surface-pressure views.',
                      hiLiftSelection='Ashton et al., arXiv:2605.19565v1, Figure 9 (18 degrees); two wing views, headings and colour legend cropped for a qualitative overview. Original unmodified figure retained.',
                      sourcePages=[c['url'] for c in cards],
                      licenses={'DrivAerNet':'CC BY-NC 4.0; educational/non-commercial use', 'HiLiftAeroML':'CC BY 4.0',
                                'EAGLE':'Published project visualization; cite Janny et al.', 'experimentalPhoto':'Supplied by user'})
    (ROOT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    blocks=[]
    for title, prefix in [('SPH simulation data','sph-data'), ('Large public simulation datasets','public-datasets'), ('Experimental measurements','experimental-data')]:
        blocks.append(f'<h2>{title}</h2><p><a href="{prefix}-light.png">White background</a> · <a href="{prefix}-dark.png">Dark background</a></p><a href="{prefix}-light.png"><img src="{prefix}-light.png" alt="{title}"></a>')
    sources=''.join(f'<li><a href="{html.escape(c["url"])}">{html.escape(c["title"])}</a> — {html.escape(c["credit"])}</li>' for c in cards)
    (ROOT / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Data streams for student projects</title><style>body{max-width:1500px;margin:30px auto;padding:0 24px;font:18px/1.5 system-ui;color:#17212b;background:white}img{width:100%;height:auto}a{color:#006f86}h2{margin-top:45px}</style><h1>Data streams for student projects</h1><p>Three alternative streams: generate SPH data, work with a large public simulation dataset, or analyse experimental measurements.</p>'+''.join(blocks)+'<h2>Sources</h2><ul>'+sources+'</ul><p>Experimental data: local propeller–wing dataset. Setup photograph supplied by the project supervisor. See <a href="provenance.json">provenance and measurement processing</a>.</p>')
    shutil.copy2(__file__, ROOT / 'build_project_data_overview.py')
    outputs=sorted(ROOT.glob('*-light.png'))+sorted(ROOT.glob('*-dark.png'))
    with zipfile.ZipFile(ROOT / 'student-project-data-overviews.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in outputs+[ROOT/'index.html',ROOT/'provenance.json',ROOT/'asset-sources.json']:
            z.write(p,p.name)
    print(json.dumps(dict(images=[p.name for p in outputs],output=str(ROOT))))


if __name__ == '__main__':
    main()
