<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';img-src data:"><title>CRFM Offline 3D Modeler · Surface Inspector</title>
<style>
*{box-sizing:border-box}body{margin:22px auto;padding:0 18px;max-width:1180px;background:#edf2f4;font:15px/1.6 system-ui;color:#172f43}h1{font-size:24px;margin:0 0 12px}small{color:#14706c;letter-spacing:2px}main{display:grid;grid-template-columns:3fr 1fr;gap:16px}section{background:white;padding:16px;border-radius:14px}canvas{width:100%;border-radius:10px;background:#0b192a;display:block}#screen{touch-action:none;cursor:grab}button,select{padding:8px 12px;background:#f5f8fa;border:1px solid #d7e1e4;border-radius:7px;color:#123;font:inherit;cursor:pointer}#save{background:#126b6c;color:white}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}#time{flex:1;accent-color:#14706c}strong{display:block;margin:9px 0}p{color:#4d6270;margin:10px 0}#stats{white-space:pre-line} @media(max-width:760px){main{grid-template-columns:1fr}#mask{max-width:240px}}
</style>
<small>LOCAL RECONSTRUCTION  /  READ-ONLY SOURCE COORDINATES</small><h1>CRFM Cross-Frame 3D Surface Modeler</h1>
<main><section>
<nav><select id="layer"><option>Filtered Fusion</option><option>Per-Frame Refined</option><option>Historical Surface</option><option>Raw Overlay</option></select><label><input id="points" type="checkbox">Source Vertices</label><label><input id="lines" type="checkbox">Construction Lines</label><button id="reset">Front</button><button id="side">Side</button><button id="back">Back</button></nav>
<canvas id="screen" width="820" height="620"></canvas>
<nav><button id="prev">Prev Frame</button><input type="range" id="time" min="0" value="0"><button id="next">Next Frame</button></nav>
<nav><b id="frame">Loading...</b><button id="save" disabled>Export Selected Surface (.OBJ)</button></nav>
<p>Drag to rotate, scroll to zoom. Source vertices and construction lines render as perspective overlays. Exported OBJ preserves all coordinates and lines with faces filtered by the active mode.</p></section>
<section><strong>Current-Frame 2D Mask</strong><canvas id="mask"></canvas><strong>Surface Provenance</strong><p>Blue: current-frame refined faces; Teal: cross-view historical faces; Orange: source vertices; White: construction lines.</p><div id="stats"></div><p>Linked vertex counts measure source points referenced by selected triangles. Source coordinates and auxiliary historical points are stored separately. Reconstructed meshes may contain open boundaries or self-intersections.</p></section></main>
<script>
const records=[/*FRAMES*/],$=s=>document.getElementById(s),canvas=$('screen'),C=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
let G,serial=0,yaw=0,pitch=0,zoom=1,prev,scale;
$('time').max=records.length-1;
async function unpack(b,T){let raw=Uint8Array.from(atob(b),c=>c.charCodeAt(0));return new T(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer())}
async function load(){
 let id=++serial,r=records[+$('time').value];$('save').disabled=true;
 let [v,f,keep,ids,m]=await Promise.all([[r.v,Float64Array],[r.f,Int32Array],[r.keep,Uint8Array],[r.ids,Int32Array],[r.m,Uint8Array]].map(a=>unpack(...a)));
 if(id!==serial)return;
 G={...r,v,f,keep,ids};let c=$('mask');c.width=c.height=r.size;let ctx=c.getContext('2d'),a=ctx.createImageData(c.width,c.height);
 for(let j=0;j<m.length;j++)a.data.set(m[j]?[98,210,197,255]:[11,25,42,255],4*j);ctx.putImageData(a,0,0);
 $('frame').textContent='Frame '+r.t+' / '+records.at(-1).t;$('save').disabled=false;select()
}
function select(){
 if(!G)return;
 const g=G,mode=$('layer').selectedIndex;
 g.faces=[];let linked=new Set(),historical=0;
 for(let i=0;i<g.keep.length;i++)if([g.keep[i],i<g.cut,i>=g.cut,true][mode]){
  g.faces.push(i);historical+=i>=g.cut;for(let j=0;j<3;j++){let k=g.f[i*3+j];if(k<g.n)linked.add(k)}
 }
 $('stats').textContent='Source Vertices: '+g.n+'\nLinked Source Pts: '+linked.size+'\nCurrent Faces: '+(g.faces.length-historical)+'\nHistory Faces: '+historical;
 const lengths=[];for(let k=0;k<g.n;k++)lengths.push(Math.hypot(...g.v.subarray(k*3,k*3+3)));
 scale=H*.45/(Math.max(...lengths.slice(0,60000))||1);draw()
}
function draw(){
 if(!G)return;
 const g=G,v=g.v,F=g.f,c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),w=Math.sin(pitch),k=scale*zoom;
 let A=new Float64Array(v.length);
 for(let i=0;i<v.length;i+=3){
  let x=v[i],y=v[i+1],z=v[i+2],d=c*z-s*x;
  A[i]=W/2+k*(c*x+s*z);A[i+1]=H/2-k*(u*y-w*d);A[i+2]=k*(w*y+u*d)
 }
 let img=C.createImageData(W,H),depth=new Float32Array(W*H).fill(-Infinity);
 for(let i of g.faces){
  let a=F[3*i]*3,b=F[3*i+1]*3,d=F[3*i+2]*3,x=A[a],y=A[a+1],z=A[a+2],p=A[b]-x,q=A[b+1]-y,h=A[b+2]-z,r=A[d]-x,t=A[d+1]-y,l=A[d+2]-z,D=p*t-q*r;
  if(Math.abs(D)<1e-9)continue;
  let nx=q*l-h*t,ny=h*r-p*l,L=.38+.62*Math.abs(-.4*nx-.55*ny+.73*D)/Math.hypot(nx,ny,D),col=i<g.cut?[110,183,254]:[88,221,197];
  let x1=Math.max(0,Math.ceil(x+Math.min(0,p,r))),x2=Math.min(W-1,Math.floor(x+Math.max(0,p,r))),y1=Math.max(0,Math.ceil(y+Math.min(0,q,t))),y2=Math.min(H-1,Math.floor(y+Math.max(0,q,t)));
  for(let Y=y1;Y<=y2;Y++)for(let X=x1;X<=x2;X++){
   let B=((X-x)*t-(Y-y)*r)/D,E=((Y-y)*p-(X-x)*q)/D;if(B<0||E<0||B+E>1)continue;
   let zz=z+B*h+E*l,j=Y*W+X;if(zz<=depth[j])continue;depth[j]=zz;
   for(let k=0;k<3;k++)img.data[4*j+k]=col[k]*L;img.data[4*j+3]=255
  }
 }
 C.putImageData(img,0,0);
 if($('lines').checked){C.strokeStyle='#eeffff';for(let line of g.lines){C.beginPath();for(let j of line)C.lineTo(A[j*3],A[j*3+1]);C.stroke()}}
 if($('points').checked){C.fillStyle='#ffba56';for(let j=0;j<g.n;j++)C.fillRect(A[3*j]-1,A[3*j+1]-1,3,3)}
}
$('time').oninput=load;$('layer').onchange=select;$('lines').onchange=$('points').onchange=draw;
for(let [key,v] of [['reset',0],['side',Math.PI/2],['back',Math.PI]])$(key).onclick=()=>{yaw=v;pitch=0;zoom=1;draw()};
for(let [key,v] of [['prev',-1],['next',1]])$(key).onclick=()=>{$('time').value=+$('time').value+v;load()};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);prev=[e.clientX,e.clientY]};
canvas.onlostpointercapture=()=>prev=null;canvas.onpointermove=e=>{if(prev){yaw+=(e.clientX-prev[0])*.01;pitch+=(e.clientY-prev[1])*.01;prev=[e.clientX,e.clientY];draw()}};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(8,Math.max(.1,zoom*Math.exp(-.001*e.deltaY)));draw()};
$('save').onclick=()=>{
 let g=G,txt=[];
 for(let j=0;j<g.v.length;j+=3){if(j<3*g.n)txt.push('# source_id '+g.ids[j/3]);txt.push('v '+g.v.subarray(j,j+3).join(' '))}
 for(let i of g.faces)txt.push('f '+Array.from(g.f.subarray(3*i,3*i+3),n=>n+1).join(' '));
 for(let l of g.lines)txt.push('l '+l.map(n=>n+1).join(' '));
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([txt.join('\n')+'\n']));a.download='surface-'+g.t+'-'+$('layer').selectedIndex+'.obj';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
load().catch(e=>$('frame').textContent='Load failed: '+e.message)
</script></html>
