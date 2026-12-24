<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><meta http-equiv=Content-Security-Policy content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline';img-src data:"><title>CRFM 2D Observation · Interface Inspector</title>
<style>
body{background:#eff4f5;color:#15334b;margin:30px auto;max-width:1040px;padding:0 18px;font:15px/1.65 system-ui}small{color:#087771;letter-spacing:2px}h1{margin:4px 0;font-size:25px}main{display:grid;grid-template-columns:1fr 1fr;gap:15px}figure,nav{background:white;padding:14px;border-radius:10px;margin:0}canvas,img{display:block;background:#112339;width:100%;margin:9px 0;border-radius:6px;image-rendering:pixelated}nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:14px 0}input,button{accent-color:#126c70;cursor:pointer}button{background:#145c69;color:white;border:none;padding:8px 12px;border-radius:6px}#step{flex:1}b{color:#006c77}#tip{min-height:25px}p{margin:10px 0} @media(max-width:640px){main{grid-template-columns:1fr}}
</style>
<small>CRFM / CR-Loop 2D Input Inspector</small><h1>Video Frames, Line Layers, and Cross-Frame Tracked Slots</h1>
<p>Inspect raw video frames, outer contours, and internal construction-line pixels frame by frame. Click any point on the right canvas to track its persistent slot ID across frames.</p>
<nav><button id="prev">Prev Frame</button><input id="step" type="range" min="0" value="1"><button id="next">Next Frame</button><strong id="counter"></strong></nav>
<main><figure>Source Video Frame<img id="photo" alt="Video frame"></figure><figure>2D Observation Layers<canvas id="plot"></canvas></figure></main>
<nav><label><input id="outline" type="checkbox" checked>Teal Contour</label><label><input id="inner" type="checkbox" checked>Amber Construction Lines</label><label><input id="dots" type="checkbox" checked>White Tracked Slots</label><button id="clear">Clear Selection</button></nav>
<b id="count"></b><p id="tip"></p>
<script>
const data=/*DATA*/,get=id=>document.getElementById(id),canvas=get('plot'),ctx=canvas.getContext('2d'),w=canvas.width=data.width,h=canvas.height=data.height,step=get('step');step.max=data.items.length-1;
let list=[],selection=null,seq=0;
async function draw(){
 const serial=++seq,i=+step.value,frame=data.items[i],image=ctx.createImageData(w,h),a=image.data,points=[],colors=[[14,30,48],[43,64,85],[44,225,206],[251,173,64]];
 get('counter').textContent=(i+1)+' / '+data.items.length+'  '+frame.t.toFixed(3)+' s';
 get('photo').src='data:image/jpeg;base64,'+frame.src;
 for(const [k,o] of Object.entries(frame.owners)){
  const m=new Uint8Array(await new Response(new Blob([Uint8Array.from(atob(o.mask),s=>s.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  for(let j=0;j<m.length;j++){
   let n=m[j];if(!n)continue;if((n===2&&!get('outline').checked)||(n===3&&!get('inner').checked))n=1;
   a.set(colors[n],j*4);a[4*j+3]=255
  }
  for(let [x,y,id,kind] of o.p)points.push({x,y,key:k+' / '+(o.part+1)+' / '+id,kind})
 }
 if(serial!==seq)return;
 ctx.putImageData(image,0,0);list=points;
 for(let p of list)if(get('dots').checked){ctx.fillStyle='white';ctx.fillRect(p.x,p.y,1.7,1.7)}
 let point=list.find(p=>p.key===selection);if(point){ctx.beginPath();ctx.arc(point.x+.5,point.y+.5,5,0,Math.PI*2);ctx.strokeStyle='#ff5985';ctx.lineWidth=1.7;ctx.stroke()}
 let count=list.filter(p=>p.kind===1).length;
 get('count').textContent='Contour slots: '+count+'  |  Interior line slots: '+(list.length-count)+'  |  Total visible: '+list.length;
 get('tip').textContent=selection?'Subject / Segment / Slot: '+selection+(point?'  |  Pixel ('+point.x+', '+point.y+')':'  |  Not visible in this frame'):'Blank frames indicate no confirmed moving subject or insufficient line observations.'
}
canvas.onclick=e=>{let b=canvas.getBoundingClientRect(),x=(e.clientX-b.left)*w/b.width,y=(e.clientY-b.top)*h/b.height;let d=7;for(let p of list){let r=Math.hypot(x-p.x,y-p.y);if(r<d){d=r;selection=p.key}}draw()};
get('clear').onclick=()=>{selection=null;draw()};step.oninput=draw;get('prev').onclick=()=>{step.value=+step.value-1;draw()};get('next').onclick=()=>{step.value=+step.value+1;draw()};for(let k of ['outline','inner','dots'])get(k).onchange=draw;draw()
</script></html>
