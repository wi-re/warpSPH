"""Export real PDF text and vector acoustic plots, with raster scientific viewports."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image
try:
    import reportlab
except ModuleNotFoundError:
    # Use the bundled pure-Python PDF libraries with the project's plotting env.
    sys.path.append('/home/lu26029/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/lib/python3.12/site-packages')
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader, PdfWriter, Transformation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'results/student_project_data_2026-11-03'
ASSETS = ROOT / 'assets'
OUT = ROOT / 'output/pdf'
SOLVER = ROOT.parent / 'solver_gallery_2026-11-03'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
SCALE = 72 / 300
THEMES = {'dark': dict(bg='#101923', ink='#f0f5fa', muted='#a7b9c9', line='#314354', accent='#6dd7d0'),
          'light': dict(bg='#ffffff', ink='#17212b', muted='#506174', line='#d7e0e7', accent='#006f86')}
pdfmetrics.registerFont(TTFont('OverviewSans', FONT))
PIL_FONT = __import__('PIL.ImageFont', fromlist=['truetype'])


class Figure:
    def __init__(self, width, height, theme, title):
        self.width, self.height, self.c = width, height, THEMES[theme]
        self.buffer = BytesIO()
        self.pdf = canvas.Canvas(self.buffer, pagesize=(width*SCALE, height*SCALE), pageCompression=1)
        self.pdf.setTitle(title)
        self.pdf.setSubject('Student project overview with selectable PDF text and embedded fonts')
        self.pdf.setAuthor('Student project data overview')
        self.rect(0, 0, width, height, self.c['bg'])

    def rect(self, x, y, width, height, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x*SCALE, (self.height-y-height)*SCALE, width*SCALE, height*SCALE, fill=1, stroke=0)

    def text(self, x, y, value, size, color=None, right=False):
        # Match the existing PIL figure layout using the same font ascent.
        ascent = PIL_FONT.truetype(FONT, size).getmetrics()[0]
        self.pdf.setFillColor(HexColor(color or self.c['ink']))
        self.pdf.setFont('OverviewSans', size*SCALE)
        method = self.pdf.drawRightString if right else self.pdf.drawString
        method(x*SCALE, (self.height-y-ascent)*SCALE, value)

    def image(self, source, box):
        image = source if isinstance(source, Image.Image) else Image.open(source)
        image = image.convert('RGBA')
        x, y, width, height = box
        ratio = min(width/image.width, height/image.height)
        w, h = image.width*ratio, image.height*ratio
        self.pdf.drawImage(ImageReader(image), (x+(width-w)/2)*SCALE,
                           (self.height-y-(height+h)/2)*SCALE,
                           width=w*SCALE, height=h*SCALE, mask='auto')

    def finish(self):
        self.pdf.showPage(); self.pdf.save(); self.buffer.seek(0)
        return self.buffer


def public(theme):
    fig = Figure(3072, 1100, theme, 'Large public simulation datasets')
    fig.text(24, 20, 'Large public simulation datasets', 46)
    fig.text(24, 83, 'Three datasets for learning flow dynamics and aerodynamic responses', 27, fig.c['muted'])
    cards = json.loads((ROOT/'provenance.json').read_text())['publicDatasets']
    for i, card in enumerate(cards):
        x=24+i*1018
        if i: fig.rect(x-12, 153, 1, 905, fig.c['line'])
        fig.text(x+8, 150, card['title'], 40)
        fig.text(x+8, 205, card['subtitle'], 27, fig.c['muted'])
        fig.image(ASSETS/card['image'], (x,255,988,540))
        fig.text(x+8, 807, card['imageCaption'], 23, fig.c['muted'])
        fig.text(x+8, 865, card['count'], 31)
        for j,line in enumerate(card['lines']): fig.text(x+8,920+41*j,line,27,fig.c['muted'])
        fig.text(x+8,1031,card['credit'],20,fig.c['muted'])
        fig.pdf.linkURL(card['url'], ((x+8)*SCALE,(1100-1060)*SCALE,(x+970)*SCALE,(1100-1028)*SCALE), relative=0)
    return fig.finish()


def sph(theme):
    fig=Figure(3072,1495,theme,'Fluid simulation with warpSPH')
    fig.text(18,22,'Fluid simulation with warpSPH',46)
    fig.text(18,76,'Examples of free-surface, compressible and vortical flows',23,fig.c['muted'])
    scenes={s['id']:s for s in json.loads((SOLVER/'scenes.json').read_text())}
    triple_hero='triple-256-5.00' if 'triple-256-5.00' in scenes else 'triple-128-5.00'
    ids=['dam-00-michel-baseline-1.15',triple_hero,'khh-512-2.50',
         'wake-periodic-768-35.00','sloshing-400-3.50','random-256-1.00']
    for j,key in enumerate(ids):
        scene=scenes[key];x=18+j%3*1018;y=125+j//3*685
        fig.text(x+12,y,scene['title'],36)
        density=scene['field']=='densities'
        caption=('Compressible flow · density' if density else
                 'Vortical flow · velocity and streamlines' if scene.get('streamlines') else
                 'Free-surface flow · velocity magnitude')
        fig.text(x+12,y+45,caption,27,fig.c['muted'])
        frame=Image.open(SOLVER/('frames-light' if theme=='light' else 'frames')/(key+'.png')).convert('RGB')
        fig.image(frame.crop((0,135,2400,1455)),(x,y+85,1000,550))
        label=('Density ρ · logarithmic scale' if scene['normalization']=='log' else 'Density ρ · stored units') if density else 'Speed |v| · '+('stored units' if key.startswith(('random','wake')) else 'm/s')
        fig.text(x+12,y+642,label,20,fig.c['muted'])
        # The original renderer palette samples become vector rectangles.
        bar=frame.crop((1160,1495,2260,1515))
        for k in range(256):
            rgb=bar.getpixel((min(1099,round((k+.5)*1100/256)),10))
            fig.rect(x+550+k*430/256,y+643,430/256+.02,12,'#%02x%02x%02x'%rgb)
        fig.text(x+550,y+657,str(scene['limits'][0]),20,fig.c['muted'])
        fig.text(x+980,y+657,str(scene['limits'][1]),20,fig.c['muted'],right=True)
    return fig.finish()


def acoustic_plot(theme):
    c=THEMES[theme];data=np.load(ASSETS/'experimental-plot-data.npz')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,
                         'text.color':c['ink'],'axes.labelcolor':c['ink'],
                         'xtick.color':c['muted'],'ytick.color':c['muted'],
                         'axes.edgecolor':c['muted'],'figure.facecolor':c['bg'],'axes.facecolor':c['bg']})
    plot,axes=plt.subplots(2,1,figsize=(6.6,6.1))
    axes[0].plot(np.arange(1024)/float(data['sampleRate'])*1000,data['waveform'],lw=1,color=c['accent'])
    axes[0].set(xlabel='Time [ms]',ylabel='Pressure [Pa]',title='Measured pressure signal',xlim=(0,20))
    f=data['frequency'];mask=(f>=100)&(f<=4000)
    axes[1].plot(f[mask]/1000,data['spectrum'][mask],lw=1,color=c['accent'])
    axes[1].set(xlabel='Frequency [kHz]',ylabel='Spectral level [dB/Hz]',title='Acoustic spectrum',xlim=(0,4))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2,color=c['muted'])
    plot.tight_layout(pad=1.5,h_pad=2.2)
    result=BytesIO();plot.savefig(result,format='pdf',facecolor=c['bg'],metadata={'CreationDate':None});plt.close(plot)
    result.seek(0);return result


def experimental(theme):
    fig=Figure(2048,1400,theme,'Experimental aeroacoustics')
    fig.text(30,22,'Experimental aeroacoustics',46)
    fig.text(30,86,'Propeller–wing interaction · wind-tunnel measurements',27,fig.c['muted'])
    fig.image(ASSETS/'experimental-setup.png',(28,155,980,1165))
    fig.text(1050,164,'45 experimental runs · 15 conditions',31)
    fig.text(1050,217,'Up to 56 microphones · 51.2 kHz',27,fig.c['muted'])
    fig.text(1050,258,'Acoustic signals, loads and wing pressures',27,fig.c['muted'])
    fig.text(1050,1257,'Example: 7 m/s · microphone 1 · 9,800 rpm',23,fig.c['muted'])
    fig.text(1050,1298,'Spectrum referenced to (20 µPa)²/Hz',23,fig.c['muted'])
    fig.text(30,1353,'Experimental setup: supplied photograph · plots: local propeller–wing measurements',22,fig.c['muted'])
    page=PdfReader(fig.finish()).pages[0]
    chart=PdfReader(acoustic_plot(theme)).pages[0]
    # Fit the vector PDF chart into the same bounding box as the original plot.
    ratio=min(980*SCALE/float(chart.mediabox.width),905*SCALE/float(chart.mediabox.height))
    w,h=float(chart.mediabox.width)*ratio,float(chart.mediabox.height)*ratio
    tx=1030*SCALE+(980*SCALE-w)/2
    ty=(1400-330-905)*SCALE+(905*SCALE-h)/2
    page.merge_transformed_page(chart,Transformation().scale(ratio).translate(tx,ty))
    result=BytesIO();writer=PdfWriter();writer.add_page(page)
    writer.add_metadata({'/Title':'Experimental aeroacoustics','/Subject':'Selectable labels and vector acoustic curves; original setup photograph'})
    writer.write(result);result.seek(0);return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    previous=ROOT.parents[1]/'tmp/pdfs/image-wrapped-originals';previous.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for prefix,build in [('public-datasets',public),('sph-data',sph),('experimental-data',experimental)]:
        for theme in ['light','dark']:
            target=OUT/f'{prefix}-{theme}.pdf'
            if target.exists() and not (previous/target.name).exists():shutil.copy2(target,previous/target.name)
            result=build(theme);target.write_bytes(result.getvalue())
            reader=PdfReader(target);assert len(reader.pages)==1
            page=reader.pages[0];content=page.extract_text();assert len(content)>500
            expected={'public-datasets':['EAGLE','DrivAerNet','HiLiftAeroML','4,000'],
                      'sph-data':['Lobovsky dam break','Triple-point interaction','Sloshing tank','Decaying turbulence','Speed'],
                      'experimental-data':['Experimental aeroacoustics','Measured pressure signal','Acoustic spectrum','Frequency','Pressure']}[prefix]
            for phrase in expected:assert phrase in content,(target,phrase)
            assert '/Font' in page['/Resources']
            receipts.append(dict(pdf=str(target.relative_to(ROOT)),pages=1,selectableText=True,
                                 extractedCharacters=len(content),embeddedImageCount=len(list(page.images)),
                                 vectorAcousticPlots=prefix=='experimental-data',sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            print(target.name,'selectable characters:',len(content),'raster viewports:',len(list(page.images)))
    (ROOT/'pdf-export-receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
    with zipfile.ZipFile(ROOT/'student-project-data-pdfs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for row in receipts:
            p=ROOT/row['pdf'];z.write(p,p.name)
    with zipfile.ZipFile(ROOT/'student-project-data-pdfs.zip') as z:assert z.testzip() is None
    shutil.copy2(ROOT/'student-project-data-pdfs.zip', ROOT/'student-project-data-selectable-pdfs.zip')
    index = ROOT/'index.html'
    if index.exists():
        index.write_text(index.read_text().replace('href="student-project-data-pdfs.zip"',
                                                  'href="student-project-data-selectable-pdfs.zip"'))
    shutil.copy2(__file__,ROOT/'export_project_data_pdfs.py')


if __name__=='__main__':main()
