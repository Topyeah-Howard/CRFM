"use strict";
// No model, file, network or environment access in the solver.
function npy(buf){
 const bytes=new Uint8Array(buf), v=new DataView(buf);
 if(bytes[0]!==147||String.fromCharCode(...bytes.slice(1,6))!=='NUMPY')throw Error('Expected a valid NPY array');
 const n=bytes[6]===1?10:12, end=n+(n===10?v.getUint16(8,true):v.getUint32(8,true));
 const h=new TextDecoder().decode(bytes.slice(n,end));
 if(!/fortran_order['"]:\s*False/.test(h))throw Error('Expected a C-contiguous NPY array');
 const shape=h.match(/shape['"]:\s*\(([^)]*)\)/)[1].split(',').map(s=>s.trim()).filter(Boolean).map(Number);
 const type=h.match(/descr['"]:\s*['"]([^'"]+)/)[1], A={'<f4':Float32Array,'<f8':Float64Array,'|b1':Uint8Array,'|u1':Uint8Array}[type];
 if(!A||shape.reduce((a,b)=>a*b,1)*A.BYTES_PER_ELEMENT!==buf.byteLength-end)throw Error('NPY dtype or byte length mismatch');
 return {shape,a:new A(buf,end)};
}
async function observations(buf){
 const d=new DataView(buf),u=i=>d.getUint16(i,true),w=i=>d.getUint32(i,true);
 let z=buf.byteLength-22;while(z>=0&&w(z)!==0x06054b50)z--;
 if(z<0)throw Error('Expected an NPZ archive containing masks and radius');
 let i=w(z+16), fields={};
 for(let l=0;l<u(z+10);l++){
  const j=w(i+42),off=j+30+u(j+26)+u(j+28),name=new TextDecoder().decode(buf.slice(i+46,i+46+u(i+28)));
  if(['masks.npy','radius.npy'].includes(name)){
   if(w(i+24)>536870912)throw Error('Individual observation array exceeds 512 MiB limit');
   let b=buf.slice(off,off+w(i+20));
   if(u(i+10)===8)b=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer();
   if(b.byteLength!==w(i+24))throw Error('Decompressed byte length mismatch');
   fields[name]=npy(b);
  }
  i+=46+u(i+28)+u(i+30)+u(i+32);
 }
 if(!fields['masks.npy']||!fields['radius.npy'])throw Error('Missing masks or radius entry in NPZ');
 return {m:fields['masks.npy'],rad:fields['radius.npy'].a[0]};
}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2], mv=(A,v)=>A.map(row=>dot(row,v)), I=()=>[[1,0,0],[0,1,0],[0,0,1]];
function solve3(M,b){
 const a=M.map((row,i)=>[...row,b[i]]);
 for(let j=0;j<3;j++){
  let k=j;for(let i=j+1;i<3;i++)if(Math.abs(a[i][j])>Math.abs(a[k][j]))k=i;
  [a[k],a[j]]=[a[j],a[k]];const c=a[j][j];if(Math.abs(c)<1e-14)return [0,0,0];
  for(let r=j;r<4;r++)a[j][r]/=c;
  for(let i=0;i<3;i++)if(i!==j){let v=a[i][j];for(let r=j;r<4;r++)a[i][r]-=v*a[j][r]}
 }
 return a.map(v=>v[3]);
}
function rotation(w){
 const t=Math.hypot(...w);if(t===0)return I();
 const [a,b,c]=w.map(v=>v/t),C=Math.cos(t),s=Math.sin(t),q=1-C;
 return [[C+a*a*q,a*b*q-c*s,a*c*q+b*s],[a*b*q+c*s,C+b*b*q,b*c*q-a*s],[a*c*q-b*s,b*c*q+a*s,C+c*c*q]];
}
function multiply(A,B){return A.map(row=>[0,1,2].map(j=>row[0]*B[0][j]+row[1]*B[1][j]+row[2]*B[2][j]))}
// Estimate a local transport for curve offsets only. Never transform the source vertices.
function advance(prior,A,B){
 let zz=0,xz=0,yz=0,rr=0,p=0,q=0,r=0,count=0;
 for(let i=0;i<A.length;i+=3){
  if(!Number.isFinite(A[i]+B[i]))continue;
  const x=A[i],y=A[i+1],z=A[i+2],dx=B[i]-x,dy=B[i+1]-y;
  zz+=z*z;xz+=x*z;yz+=y*z;rr+=x*x+y*y;p-=z*dy;q+=z*dx;r+=x*dy-y*dx;count++;
 }
 if(count<3)return prior;
 return multiply(rotation(solve3([[zz,0,-xz],[0,zz,-yz],[-xz,-yz,rr]],[p,q,r])),prior);
}
// Oriented pixel-cell borders preserve internal holes. No topology is read from disk.
function contours(mask,S){
 const W=S+1,adj=new Map();
 function add(a,b){if(!adj.has(a))adj.set(a,[]);adj.get(a).push(b)}
 let area=0;
 for(let y=0;y<S;y++)for(let x=0;x<S;x++){
  let k=y*S+x;if(!mask[k])continue;area++;let p=y*W+x;
  if(!y||!mask[k-S])add(p,p+1);
  if(x===S-1||!mask[k+1])add(p+1,p+W+1);
  if(y===S-1||!mask[k+S])add(p+W+1,p+W);
  if(!x||!mask[k-1])add(p+W,p);
 }
 const paths=[];
 while(adj.size){
  const start=adj.keys().next().value;let p=start,loop=[];
  do{
   loop.push([p%W-.5,Math.floor(p/W)-.5]);
   const now=p,ls=adj.get(now);if(!ls)break;p=ls.pop();if(!ls.length)adj.delete(now);
  }while(p!==start);
  if(loop.length>2){loop.push(loop[0]);paths.push(loop)}
 }
 return {paths,area};
}
function frameData(ctx,t){
 const {T,N,S,scale,c,X,M}=ctx, xyz=X.subarray(t*N*3,(t+1)*N*3),mask=M.subarray(t*S*S,(t+1)*S*S);
 const points=[],byID=[];
 for(let i=0;i<N;i++){
  const j=i*3,x=xyz[j],y=xyz[j+1],z=xyz[j+2];
  if(!Number.isFinite(x+y+z))continue;
  const a=[c+x*scale,c-y*scale,i,z];points.push(a);byID[i]=a;
 }
 return {xyz,mask,points,byID};
}
function observe(ctx,t){
 const {mask,points,byID}=frameData(ctx,t),{paths,area}=contours(mask,ctx.S);
 const cell=Math.max(1,Math.sqrt(area/Math.max(1,points.length))), stride=ctx.S+4;
 const grid=new Map();
 for(let p of points){let k=Math.floor(p[0]/cell)+stride*Math.floor(p[1]/cell);if(!grid.has(k))grid.set(k,[]);grid.get(k).push(p)}
 let out=new Map();
 for(let path of paths){
  const ids=[];let run;
  for(let j=0;j<path.length;j++){
   const [x,y]=path[j],key=Math.floor(x/cell)+stride*Math.floor(y/cell);
   let best=cell*cell,id=-1;
   for(let yy=-1;yy<=1;yy++)for(let xx=-1;xx<=1;xx++){
    const bucket=grid.get(key+xx+yy*stride);if(!bucket)continue;
    for(let p of bucket){
     const d=(x-p[0])**2+(y-p[1])**2;
     if(d<best){best=d;id=p[2]}
    }
   }
   if(id<0)continue;
   if(!run||run.id!==id){run={id,j,best};ids.push(run)}
   else if(best<run.best){run.j=j;run.best=best}
  }
  for(let k=1;k<ids.length;k++){
   const a=ids[k-1],b=ids[k];let u=byID[a.id],v=byID[b.id],dx=v[0]-u[0],dy=v[1]-u[1],L=Math.hypot(dx,dy);
   if(L<2)continue;
   let arc=0,A=0,B=0,C=0,n=0;
   for(let j=a.j;j<=b.j;j++){
    const [x,y]=path[j];if(j>a.j)arc+=Math.hypot(x-path[j-1][0],y-path[j-1][1]);
    const h=((x-u[0])*dx+(y-u[1])*dy)/(L*L);if(h<=0||h>=1)continue;
    const val=((y-u[1])*dx-(x-u[0])*dy)/L,g=4*h*(1-h);
    A+=g*g;B+=g*val;C+=val*val;n++;
   }
   if(!n||arc>Math.PI*L/2+cell)continue;
   let i0=Math.min(a.id,b.id),i1=Math.max(a.id,b.id),key=i0*ctx.N+i1;
   const R=ctx.R[t],normal=R[0].map((x,i)=>(-dy*x-dx*R[1][i])/L);
   if(!out.has(key)||n>out.get(key).n)out.set(key,{key,t,A,B,C,n,normal,path,lo:a.j,hi:b.j});
  }
 }
 // For measured internal lines the supplied IDs are authoritative.
 // No nearest-neighbour rematching, endpoint motion or fabricated connecting pixels.
 const frame=ctx.guides?.[t];
 if(frame)for(const [i,j,raw] of frame.links){
  const u=byID[i],v=byID[j];
  if(!u||!v)throw Error('Construction-line endpoints are not aligned');
  const dx=v[0]-u[0],dy=v[1]-u[1],L=Math.hypot(dx,dy);
  if(L<1e-8)throw Error('Degenerate coincident endpoints');
  const path=raw.map(([x,y])=>[x+frame.offset[0],y+frame.offset[1]]);
  let A=0,B=0,C=0,n=0;
  for(let k=1;k+1<path.length;k++){
   const [x,y]=path[k],h=((x-u[0])*dx+(y-u[1])*dy)/(L*L);
   if(h<=0||h>=1)continue;
   const val=((y-u[1])*dx-(x-u[0])*dy)/L,g=4*h*(1-h);
   A+=g*g;B+=g*val;C+=val*val;n++;
  }
  const key=i*ctx.N+j,R=ctx.R[t],normal=R[0].map((x,a)=>(-dy*x-dx*R[1][a])/L);
  out.set(key,{key,t,A,B,C,n,normal,path,lo:0,hi:path.length-1,internal:true});
 }
 return out;
}
function fit(rows){
 const M=I().map(r=>r.map(()=>0)),b=[0,0,0];
 for(let {A,B,normal:v} of rows)for(let i=0;i<3;i++){
  b[i]+=B*v[i];for(let j=0;j<3;j++)M[i][j]+=A*v[i]*v[j];
 }
 // Reduce the effect of poorly observed directions using trace-normalized ridge.
 const ridge=(M[0][0]+M[1][1]+M[2][2])/Math.sqrt(rows.reduce((s,r)=>s+r.n,0));
 for(let j=0;j<3;j++)M[j][j]+=ridge;
 return solve3(M,b);
}
function error(row,d){
 const y=dot(row.normal,d);return Math.max(0,row.C-2*y*row.B+y*y*row.A);
}
function choose(rows){
 if(rows.length<6)return null;
 let a=rows.slice(0,Math.floor(rows.length*2/3)),b=rows.slice(a.length),d=fit(a);
 const gain=b.reduce((s,r)=>s+r.C-error(r,d),0);
 const n=b.reduce((s,r)=>s+r.n,0),base=b.reduce((s,r)=>s+r.C,0);
 // BIC penalty for three extra free components. A pixel is the measurement unit.
 if(n<=3||base<=0||n*Math.log(base/Math.max(1e-12,base-gain))<=3*Math.log(n))return null;
 return fit(rows);
}
async function run(xyz,obs,guides=null,progress=()=>{}){
 let [T,N,D]=xyz.shape,[tt,S,W]=obs.m.shape,c=(S-1)/2;
 if(xyz.shape.length!==3||D!==3||T!==tt||T<5||S!==W||obs.m.shape.length!==3||!(obs.rad>0)||!Number.isFinite(obs.rad)||!N||S<2)throw Error('XYZ [T,N,3] and masks [T,S,S] must be frame-aligned with at least 5 frames');
 if(guides&&(!Array.isArray(guides)||guides.length!==T))throw Error('2D guide-line table must be aligned frame-by-frame');
 const ctx={X:xyz.a,M:obs.m.a,T,N,S,c,scale:c/obs.rad,guides,R:[I()],models:new Map(),split:Math.floor(T*.8)};
 const edgeList=[],zero=[0,0,0],stats={frames:T,fit_frames:ctx.split,check_frames:T-ctx.split,fit_pairs:0,curved:0,common_observations:0,curve_observations:0,observations:0,pixels:0,straight_sse:0,adjusted_sse:0};
 ctx.stats=stats;ctx.edgeList=edgeList;ctx.scores=[];
 const seen=new Map();
 for(let t=0;t<T;t++){
  if(t>0){const off=t*N*3;ctx.R.push(advance(ctx.R[t-1],ctx.X.subarray(off-3*N,off),ctx.X.subarray(off,off+3*N)))}
  if(t===ctx.split){
   for(const [key,rows] of seen){const d=choose(rows);ctx.models.set(key,d||zero);if(d)stats.curved++}
   stats.fit_pairs=seen.size;seen.clear()
  }
  const o=observe(ctx,t);edgeList.push(Array.from(o.keys()));
  let count=0,n=0,before=0,after=0;
  for(const [key,r] of o){
   if(t<ctx.split){if(!r.n)continue;if(!seen.has(key))seen.set(key,[]);seen.get(key).push({A:r.A,B:r.B,C:r.C,n:r.n,normal:r.normal});continue}
   stats.observations++;
   if(!ctx.models.has(key))continue;
   const d=ctx.models.get(key);stats.common_observations++;if(d!==zero)stats.curve_observations++;
   count++;n+=r.n;before+=r.C;after+=error(r,d);
  }
  if(t>=ctx.split){stats.pixels+=n;stats.straight_sse+=before;stats.adjusted_sse+=after;ctx.scores.push([t,count,n,before,after])}
  if(t%20===0)await progress(t,T);
 }
 stats.straight_rmse=stats.pixels?Math.sqrt(stats.straight_sse/stats.pixels):null;
 stats.adjusted_rmse=stats.pixels?Math.sqrt(stats.adjusted_sse/stats.pixels):null;
 return ctx;
}
