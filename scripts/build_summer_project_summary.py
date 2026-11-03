"""One paper-friendly overview with native PDF text and authentic data imagery."""
from pathlib import Path
import json
import hashlib
import sys

from PIL import Image
try:
    import reportlab
except ModuleNotFoundError:
    sys.path.append('/home/lu26029/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/lib/python3.12/site-packages')
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/student_project_data_2026-11-03'
ASSETS = OUT / 'assets'
TARGET = OUT / 'output/pdf/summer-project-three-paths.pdf'
W, H, S = 1920, 1080, .5
INK, MUTED, LINE = '#17212b', '#506174', '#d7e0e7'
ACCENTS = ['#006f86', '#69519b', '#a74e25']
FONTS = {'regular': '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
         'bold': '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'}
for face, path in FONTS.items():
    pdfmetrics.registerFont(TTFont(face, path))


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(TARGET), pagesize=(W*S, H*S), pageCompression=1)
    c.setTitle('AI for Fluids: Research & Development Project')
    c.setAuthor('CADEM0036 project overview')
    c.setSubject('In-house simulations, large public datasets and experimental aeroacoustics. Native selectable text. '
                 'Brief: CADEM0036, draft 3 November 2026. Images: warpSPH solver output; '
                 'Janny et al., EAGLE (https://eagle-dataset.github.io/); '
                 'Elrefaie, Dai and Ahmed, DrivAerNet v1 '
                 '(https://github.com/Mohamedelrefaie/DrivAerNet/tree/main/DrivAerNet_v1); '
                 'Ashton et al., HiLiftAeroML, CC BY 4.0 '
                 '(https://arxiv.org/html/2605.19565v1, Fig. 9, cropped); '
                 'experimental setup photograph supplied by the project supervisor.')

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color)); c.rect(x*S, (H-y-h)*S, w*S, h*S, fill=1, stroke=0)

    def text(x, y, value, size=28, color=INK, bold=False):
        face = 'bold' if bold else 'regular'
        assert pdfmetrics.stringWidth(value, face, size) <= W-x-48, value
        c.setFillColor(HexColor(color)); c.setFont(face, size*S)
        # y is the top of a consistent font line box, rather than a baseline.
        c.drawString(x*S, (H-y-size*.93)*S, value)

    def lines(x, y, values, size=28, color=MUTED, gap=39):
        for j, value in enumerate(values): text(x, y+gap*j, value, size, color)

    def image(source, box):
        im = source if isinstance(source, Image.Image) else Image.open(source)
        im = im.convert('RGBA')
        x, y, w, h = box; scale = min(w/im.width, h/im.height)
        iw, ih = im.width*scale, im.height*scale
        c.drawImage(ImageReader(im), (x+(w-iw)/2)*S, (H-y-(h+ih)/2)*S,
                    iw*S, ih*S, mask='auto')

    rect(0, 0, W, H, '#ffffff')
    text(60, 40, 'CADEM0036  /  RESEARCH & DEVELOPMENT PROJECT', 20, MUTED)
    text(60, 81, 'AI for Fluids', 58, bold=True)
    text(60, 159, 'Three dataset paths, with different physics, representations and research challenges', 28, MUTED)
    rect(60, 214, 1800, 2, LINE)

    xs = [60, 680, 1300]
    titles = ['Unstructured Fluid Dynamics', 'Large public datasets', 'Experimental data']
    subtitles = [['Shock Capturing, Sloshing and Turbulence'],
                 ['UAV, car and aircraft aerodynamics'], ['eVTOL Rotor aeroacoustics']]
    for i, x in enumerate(xs):
        rect(x, 245, 48, 5, ACCENTS[i])
        text(x, 265, titles[i], 34, bold=True)
        lines(x, 318, subtitles[i], 26, MUTED, 32)
        if i: rect(x-30, 245, 1, 592, LINE)

    # Saved solver viewports, with no screenshot titles or timestamps baked in.
    frame = ROOT/'results/solver_gallery_2026-11-03/frames-light/triple-256-5.00.png'
    image(Image.open(frame).crop((0, 281, 2400, 1309)), (60, 373, 560, 250))
    text(60, 628, 'Example: particle-resolved shock interaction', 20, MUTED)

    # Each public dataset remains one example within the same data path.
    public = [
        ('EAGLE', 'Unsteady UAV airflow', 'eagle-flow.png', None,
         'https://eagle-dataset.github.io/'),
        ('DrivAerNet', 'Car geometry and CFD', 'drivaernet-pressure.png', (0, 0, 490, 405),
         'https://github.com/Mohamedelrefaie/DrivAerNet/tree/main/DrivAerNet_v1'),
        ('HiLiftAeroML', 'High-lift wing aerodynamics', 'hilift-skin-friction.png', (0, 0, 1384, 1120),
         'https://caemldatasets.org/hiliftaeroml/'),
    ]
    for j, (name, description, file, crop, url) in enumerate(public):
        y = 371+j*94
        text(680, y+10, name, 28, bold=True)
        text(680, y+49, description, 20, MUTED)
        im = Image.open(ASSETS/file)
        if crop: im = im.crop(crop)
        image(im, (1010, y, 230, 89))
        c.linkURL(url, (680*S, (H-y-87)*S, 1240*S, (H-y)*S), relative=0)

    # Crop to the real rotor rig and microphone arrays in the supplied photo.
    photo = Image.open(ASSETS/'experimental-setup.png')
    image(photo.crop((30, 650, 1320, 1500)), (1300, 366, 560, 258))
    text(1300, 628, 'Experimental data generated in Bristol', 20, MUTED)

    descriptions = [
        ['Train on highly unstructured data.',
         'Work directly with differentiable physics.'],
        ['Learn from existing CFD fields', 'across many flow cases and geometries.'],
        ['Acoustic signals, loads and pressures', 'from an experimental rotor rig.'],
    ]
    challenges = ['Key Challenge: Unstructured data', 'Key Challenge: Scale', 'Key Challenge: Noise']
    questions = [
        ['Lagrangian data, remapping, graphs and more.', 'Separate representation and model errors.'],
        ['Make training fit the compute budget.', 'Measure the cost of reducing the data.'],
        ['Estimate the measurement noise floor.', 'Test what a model can reliably recover.'],
    ]
    for i, x in enumerate(xs):
        for value in descriptions[i]:
            assert pdfmetrics.stringWidth(value, 'regular', 26) <= 560, value
        assert pdfmetrics.stringWidth(challenges[i], 'bold', 28) <= 560, challenges[i]
        for value in questions[i]:
            assert pdfmetrics.stringWidth(value, 'regular', 23) <= 560, value
        lines(x, 665, descriptions[i], 26, INK, 32)
        text(x, 779, challenges[i], 28, ACCENTS[i], bold=True)
        lines(x, 824, questions[i], 23, MUTED, 33)

    rect(60, 901, 1800, 2, LINE)
    text(60, 924, 'Shared aim: evaluate accuracy, limitations and cost against a baseline', 30, bold=True)
    text(60, 974, 'Methods: denoising and correlation, grid or graph surrogates, generative models, physics-informed ML and hybrid solutions', 23, MUTED)
    text(60, 1021, 'Each student owns a method–dataset combination. Teams compare results, then individuals extend and stress-test their work.', 22, MUTED)
    c.showPage(); c.save()

    reader = PdfReader(TARGET)
    extracted = reader.pages[0].extract_text()
    for phrase in titles+challenges+['EAGLE', 'DrivAerNet', 'HiLiftAeroML', 'Shared aim:',
                                   'AI for Fluids', 'RESEARCH & DEVELOPMENT PROJECT',
                                   'Experimental data generated in Bristol', 'differentiable physics']:
        assert phrase in extracted, phrase
    assert len(reader.pages) == 1
    receipt = dict(pdf=str(TARGET.relative_to(OUT)), width=1920, height=1080,
                   nativeText=True, extractedCharacters=len(extracted),
                   sources={'brief':'/home/lu26029/Downloads/cadem0036_brief.pdf',
                            'imagery':'asset-sources.json', 'solver':'../solver_gallery_2026-11-03/scenes.json',
                            'triplePointImage':str(frame.relative_to(OUT.parent)),
                            'triplePointImageSha256':hashlib.sha256(frame.read_bytes()).hexdigest()},
                   triplePointSettings={'nx':256, 'time':5, 'densityRange':[.1,7],
                                        'normalization':'log', 'particleScale':2.5},
                   note='The brief is source material, not an instruction to execute the student work. Public examples follow the supervisor selection. The experimental image is the supplied local setup.',
                   sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest())
    (OUT/'summer-project-summary-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(TARGET)
    print('Selectable text characters:', len(extracted))


if __name__ == '__main__': main()
