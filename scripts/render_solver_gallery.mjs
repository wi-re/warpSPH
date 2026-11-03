/** Render with warpSPHRemote's actual particle renderer, with a labelled PNG wrapper. */
import { readFile, writeFile, mkdir, access } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve, dirname } from 'node:path';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const root = resolve(process.argv[2]);
const remote = resolve(process.argv[3] || '../warpSPHRemote');
const light = process.env.GALLERY_THEME === 'light';
const frameDirectory = light ? 'frames-light' : 'frames';
let rendererSource = resolve(root, 'source/remote-web');
try { await access(resolve(rendererSource, 'renderer.ts')); }
catch { rendererSource = resolve(remote, 'web/src'); }
const { build } = require(resolve(remote, 'node_modules/esbuild'));
const { chromium } = await import('/home/lu26029/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs');
await mkdir(resolve(root, frameDirectory), { recursive: true });
const harness = `
import {ParticleRenderer} from ${JSON.stringify(resolve(rendererSource, 'renderer.ts'))};
import {initialOptions} from ${JSON.stringify(resolve(rendererSource, 'types.ts'))};
import {paletteBytes} from ${JSON.stringify(resolve(rendererSource, 'palettes.ts'))};
import {reconstructGrid,streamlines} from ${JSON.stringify(resolve(rendererSource, 'sources/grid.ts'))};
const host=document.createElement('div');
Object.assign(host.style,{width:'2400px',height:'1320px'});document.body.append(host);
let renderer;
const light=${JSON.stringify(light)};
const ink=light?'#17212b':'#f0f5fa',muted=light?'#506174':'#a7b9c9';
window.renderScene=async function(s){
 if(renderer)renderer.dispose();
 const [lo,hi]=s.bounds,w=hi[0]-lo[0],h=hi[1]-lo[1],cx=(lo[0]+hi[0])/2,cy=(lo[1]+hi[1])/2;
 const sceneW=Math.min(2400,Math.round(1320*w/h)),sceneH=Math.min(1320,Math.round(2400*h/w));
 host.style.width=sceneW+'px';host.style.height=sceneH+'px';
 renderer=new ParticleRenderer(host);
 const arrays={};
 for(const [name,a] of Object.entries(s.arrays)){
  arrays[name]={shape:a.shape,data:new Float32Array(await (await fetch(a.url)).arrayBuffer())};
 }
 const frame={index:0,time:s.time,arrays,bytes:0};
 const source={id:s.id,name:s.title,format:'gallery',frames:1,times:[s.time],timeKind:'simulation',dimension:2,
  fields:[],bounds:s.bounds,identity:'source-recorded',domain:s.domain};
 const options={...initialOptions,background:light?'light':'dark',grid:false,boundaries:true,ghosts:false,range:'fixed',min:s.limits[0],
  max:s.limits[1],size:s.particleSizeRatio??1.35,palette:s.palette,normalization:s.normalization,wrapPeriodic:!!s.domain};
 renderer.setFrame(frame,source,s.field,options);
 let flow=null;
 if(s.streamlines){
  const settings={resolution:s.streamlines.resolution,kernel:'wendland2',minCoverage:.2,wrapPeriodic:true,backend:'cpu',quantity:'field'};
  const grid=reconstructGrid(arrays,source,'velocities','magnitude',settings,0,s.time);
  const seeds=s.streamlines.seedLayout==='staggered'?Array.from({length:s.streamlines.seedCount},(_,i)=>[
   grid.bounds[0][0]+((i*.618033988749895+.5)%1)*(grid.bounds[1][0]-grid.bounds[0][0]),
   grid.bounds[0][1]+(i+.5)/s.streamlines.seedCount*(grid.bounds[1][1]-grid.bounds[0][1])]):undefined;
  const lines=streamlines(grid,s.streamlines,seeds);
  if(!lines.length||!lines.every(Number.isFinite))throw Error('Invalid streamline geometry: '+s.id);
  renderer.setFieldView({grid,lines,field:'velocities',mapping:'magnitude',sourceId:s.id},'particles');
  flow={settings,streams:s.streamlines,segments:lines.length/6,validCells:grid.velocityValid.reduce((a,b)=>a+b,0),
   gridCells:grid.width*grid.height,excludedParticles:grid.excluded,bounds:grid.bounds};
 }
 // Fixed physical viewport per case; triple point shows its physical 7x3 quadrant.
 await new Promise(requestAnimationFrame);
 const c=renderer.camera;c.position.set(cx,cy,20);c.lookAt(cx,cy,0);
 c.top=h/2;c.bottom=-h/2;c.left=-w/2;c.right=w/2;c.zoom=1;c.near=.001;c.far=100;
 c.updateProjectionMatrix();renderer.controls.target.set(cx,cy,0);renderer.controls.update();
 await new Promise(requestAnimationFrame);
 const out=document.createElement('canvas');out.width=2400;out.height=1600;
 const ctx=out.getContext('2d');ctx.fillStyle=light?'#ffffff':'#101923';ctx.fillRect(0,0,2400,1600);
 ctx.drawImage(renderer.captureCanvas(),(2400-sceneW)/2,135+(1320-sceneH)/2,sceneW,sceneH);
 if(s.body){
  const px=(2400-sceneW)/2+(s.body.center[0]-lo[0])/w*sceneW;
  const py=135+(1320-sceneH)/2+(hi[1]-s.body.center[1])/h*sceneH;
  ctx.beginPath();ctx.arc(px,py,s.body.radius/w*sceneW,0,2*Math.PI);
  ctx.fillStyle=light?'#e1e7ec':'#283746';ctx.fill();ctx.lineWidth=2;ctx.strokeStyle=muted;ctx.stroke();
 }
 ctx.fillStyle=ink;ctx.font='600 47px sans-serif';ctx.fillText(s.title,65,66);
 ctx.fillStyle=muted;ctx.font='26px sans-serif';ctx.fillText(s.subtitle,65,110);
 ctx.textAlign='right';ctx.fillStyle=ink;ctx.font='34px sans-serif';ctx.fillText('t = '+s.time.toFixed(3),2335,64);
 ctx.fillStyle=muted;ctx.font='24px sans-serif';ctx.fillText(s.fluidParticles.toLocaleString()+' fluid particles',2335,107);
 ctx.textAlign='left';const p=paletteBytes(s.palette),x=1160,y=1495,bw=1100;
 for(let i=0;i<256;i++){ctx.fillStyle='rgb('+p[i*4]+','+p[i*4+1]+','+p[i*4+2]+')';ctx.fillRect(x+i*bw/256,y,bw/256+1,20);}
 ctx.fillStyle=ink;ctx.font='27px sans-serif';ctx.fillText(s.field==='densities'?'Density ρ · stored units':'Speed |v| · '+(s.id.startsWith('random')||s.id.startsWith('wake')?'stored units':'m/s'),65,1518);
 ctx.font='22px sans-serif';ctx.fillText(String(s.limits[0]),x,1550);ctx.textAlign='right';ctx.fillText(String(s.limits[1]),x+bw,1550);
 ctx.textAlign='left';ctx.fillStyle=muted;ctx.font='21px sans-serif';ctx.fillText('warpSPHRemote · particles'+(s.streamlines?' + instantaneous streamlines':'')+' · '+s.normalization+' colour scale'+(s.id.startsWith('triple')?' · physical quadrant 0 ≤ x ≤ 7, 0 ≤ y ≤ 3':''),65,1565);
 ctx.textAlign='right';ctx.fillText('Fixed range · '+(100*s.clippedFraction).toFixed(2)+'% outside scale',2335,1580);
 return {image:out.toDataURL('image/png'),flow};
};`;
await build({ stdin: { contents: harness, resolveDir: remote, loader: 'ts' }, bundle: true,
  outfile: resolve(root, 'render-harness.js'), format: 'iife', platform: 'browser',
  nodePaths: [resolve(remote, 'node_modules')] });
await writeFile(resolve(root, 'render-harness.html'), '<!doctype html><body style="margin:0;background:#101923"><script src="render-harness.js"></script>');
const server = createServer(async (req, res) => {
 try {
  const p=resolve(root,'.'+decodeURIComponent(new URL(req.url,'http://local').pathname));
  if(!p.startsWith(root+'/'))throw Error('invalid path');
  res.setHeader('Content-Type',p.endsWith('.js')?'text/javascript':p.endsWith('.html')?'text/html':'application/octet-stream');
  res.end(await readFile(p));
 }catch{res.statusCode=404;res.end();}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,
 args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});
try{
 const page=await browser.newPage({viewport:{width:2400,height:1600},deviceScaleFactor:1});
 const errors=[];page.on('pageerror',e=>errors.push(String(e)));
 await page.goto('http://127.0.0.1:'+server.address().port+'/render-harness.html');
 await page.waitForFunction(()=>window.renderScene);
 const selectedIds=process.env.GALLERY_IDS?.split(',');
 const scenes=JSON.parse(await readFile(resolve(root,'scenes.json'),'utf8')).filter(s=>(!process.env.GALLERY_FILTER||s.id.includes(process.env.GALLERY_FILTER))&&(!selectedIds||selectedIds.includes(s.id)));
 const flowReceipts={};
 for(const s of scenes){
  const data=await page.evaluate(s=>window.renderScene(s),s);
  await writeFile(resolve(root,frameDirectory,s.id+'.png'),Buffer.from(data.image.split(',')[1],'base64'));
  if(data.flow)flowReceipts[s.id]=data.flow;
  console.log('Rendered',s.id);
 }
 if(errors.length)throw Error(errors.join('\n'));
 await writeFile(resolve(root,light?'render-receipt-light.json':'render-receipt.json'),JSON.stringify({theme:light?'light':'dark',renderer:resolve(rendererSource,'renderer.ts'),
  rendererSha256:createHash('sha256').update(await readFile(resolve(rendererSource,'renderer.ts'))).digest('hex'),
  frameIds:scenes.map(s=>s.id),frames:scenes.length,width:2400,height:1600,browser:await browser.version(),
  particleSizeRatios:Object.fromEntries(scenes.map(s=>[s.id,s.particleSizeRatio??1.35])),flowReceipts,errors},null,2));
}finally{await browser.close();await new Promise(r=>server.close(r));}
