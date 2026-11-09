#!/usr/bin/env python3
"""Join explicitly listed continuous VisPy segments, preserving raw originals."""
from pathlib import Path
import argparse,hashlib,json,subprocess,importlib.util


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,codec_name','-of','json',str(path)],text=True))['streams'][0]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--segments',nargs='+',type=Path,required=True)
    ap.add_argument('--out-stem',type=Path,required=True)
    ap.add_argument('--start-step',type=int,default=1);ap.add_argument('--start-time',type=float,default=0.)
    ap.add_argument('--title',required=True);ap.add_argument('--note',required=True)
    ap.add_argument('--encode-missing',action='store_true',help='Encode preserved VisPy PNGs when a runtime exception skipped final movie export')
    a=ap.parse_args();stem=a.out_stem.resolve();stem.parent.mkdir(parents=True,exist_ok=True)
    def output(suffix):return stem.with_name(stem.name+suffix)
    parts=[];execution=[]
    for segment in a.segments:
        execution += [json.loads(line) for line in (segment/'execution.jsonl').read_text().splitlines() if line]
        movies=[p for p in segment.rglob('output.mp4') if p.parent.name!='images']
        if not movies and a.encode_missing:
            images=[p for p in segment.rglob('images') if list(p.glob('frame_*.png'))]
            assert len(images)==1,segment
            spec=importlib.util.spec_from_file_location('qualification_media',Path(__file__).resolve().parents[2]/'src/warpSPH/runner/media.py')
            media=importlib.util.module_from_spec(spec);spec.loader.exec_module(media)
            media.encodeFrames(str(images[0]),destination=str(images[0].parent),gif=False)
            movies=[images[0].parent/'output.mp4']
        assert len(movies)==1,segment
        movie=movies[0].resolve();parts.append(dict(run=str(segment.resolve()),path=str(movie),stream=probe(movie),sha256=hashlib.sha256(movie.read_bytes()).hexdigest()))
    assert [r['step'] for r in execution]==list(range(a.start_step,execution[-1]['step']+1))
    assert all(r['t']==(execution[i-1]['t'] if i else a.start_time)+r['dt'] for i,r in enumerate(execution))
    assert len({(p['stream']['width'],p['stream']['height'],p['stream']['r_frame_rate'],p['stream']['codec_name']) for p in parts})==1
    concat=output('-concat.txt');concat.write_text(''.join("file '"+p['path'].replace("'","'\\''")+"'\n" for p in parts));raw=output('-raw.mp4')
    subprocess.run(['ffmpeg','-v','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-y',str(raw)],check=True)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';title=output('-title.txt');title.write_text(a.title);note=output('-note.txt');note.write_text(a.note)
    filters=f"drawbox=x=0:y=22:w=iw:h=38:color=white:t=fill,drawtext=fontfile={font}:textfile={title}:expansion=none:fontcolor=black:fontsize=16:x=(w-tw)/2:y=25,drawtext=fontfile={font}:textfile={note}:expansion=none:fontcolor=black:fontsize=12:x=(w-tw)/2:y=45"
    video=output('.mp4');subprocess.run(['ffmpeg','-v','error','-i',str(raw),'-vf',filters,'-c:v','libx264','-preset','veryfast','-crf','20','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(video)],check=True)
    stream=probe(video);assert int(stream['nb_read_frames'])==sum(int(p['stream']['nb_read_frames']) for p in parts)
    for label,n in [('first',0),('last',int(stream['nb_read_frames'])-1)]:
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf','select=eq(n\\,'+str(n)+')','-frames:v','1','-y',str(output('-'+label+'.png'))],check=True)
    report=dict(parts=parts,video=str(video),stream=stream,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),endpoint=execution[-1]['t'],steps=len(execution),startStep=a.start_step,startTime=a.start_time,continuous=True,title=a.title,note=a.note,presentation='Only title annotation changes; original numerical frames, raw videos, hashes and concatenation preserved.')
    output('-manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='parts'}),flush=True)

if __name__=='__main__':main()
