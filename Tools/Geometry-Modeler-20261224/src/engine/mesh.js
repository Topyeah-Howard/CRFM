// Bowyer-Watson in observation space. The temporary enclosing triangle is discarded.
function triangulate(points,S){
 const p=points.concat([[-4*S,-4*S],[6*S,-4*S],[-4*S,6*S]]),n=points.length;
 function tri(i,j,k){
  let [x,y]=p[i],a=p[j][0]-x,b=p[j][1]-y,c=p[k][0]-x,d=p[k][1]-y,det=2*(a*d-b*c);
  if(!det)return;
  let u=(d*(a*a+b*b)-b*(c*c+d*d))/det,v=(a*(c*c+d*d)-c*(a*a+b*b))/det;
  return {x:x+u,y:y+v,r:u*u+v*v,f:det<0?[i,j,k]:[i,k,j]};
 }
 let list=[tri(n,n+1,n+2)];
 const seen=new Set();
 for(let i=0;i<n;i++){
  let [x,y]=p[i],id=x+'_'+y;if(seen.has(id))continue;seen.add(id);
  const edges=new Map(),keep=[];
  for(const t of list){
   if((t.x-x)**2+(t.y-y)**2>t.r){keep.push(t);continue}
   for(let j=0;j<3;j++){
    const a=t.f[j],b=t.f[(j+1)%3],key=Math.min(a,b)*(n+3)+Math.max(a,b);
    if(edges.has(key))edges.delete(key);else edges.set(key,[a,b]);
   }
  }
  for(let edge of edges.values()){const q=tri(...edge,i);if(q)keep.push(q)}
  list=keep;
 }
 return list.filter(t=>t.f.every(i=>i<n)).map(t=>t.f);
}
function build(ctx,t,curved=true){
 const {xyz,points,mask}=frameData(ctx,t),{c,S,scale,N}=ctx;
 const map=new Map(),vertices=[],lines=[],keys=[],faces=[],chain=new Map();
 for(let p of points){
  const id=p[2];map.set(id,vertices.length);
  vertices.push(Array.from(xyz.subarray(id*3,id*3+3)));
 }
 let bendCount=0;
 for(let k of ctx.edgeList[t]){
  let a=map.get(Math.floor(k/N)),b=map.get(k%N);
  if(a===undefined||b===undefined)throw Error('Missing line-segment endpoint');
  const d=curved&&ctx.models.get(k),list=[a];
  if(d&&dot(d,d)>0){
   bendCount++;
   const offset=mv(ctx.R[t],d),n=Math.max(2,Math.ceil(Math.sqrt(4*Math.hypot(...d))));
   for(let j=1;j<n;j++){
    const h=j/n;list.push(vertices.length);
    vertices.push(vertices[a].map((x,l)=>x*(1-h)+vertices[b][l]*h+4*h*(1-h)*offset[l]/scale));
   }
  }
  list.push(b);lines.push(list);keys.push(k);
  if(list.length>2)chain.set(k,list);
 }
 const xy=vertices.map(v=>[c+scale*v[0],c-scale*v[1]]);
 const attached=new Set(),basis=[],history=Math.max(1,ctx.history||30),start=Math.max(0,t-history+1);
 // All frames are visited. Offset samples move with the inferred object, not with the camera raster.
 const aux=[];
 for(const seq of lines)for(let j=1;j+1<seq.length;j++){
   const a=seq[0],b=seq[seq.length-1],u=j/(seq.length-1),k=seq[j];
   const diff=vertices[k].map((v,q)=>v-(1-u)*vertices[a][q]-u*vertices[b][q]);
   aux.push([k,a,b,u,[0,1,2].map(q=>ctx.R[t].reduce((s,row,h)=>s+row[q]*diff[h],0))]);
 }
 for(let h=t;h>=start;h--){
  const X=ctx.X,aligned=new Float64Array(2*vertices.length);
  for(let i=0;i<points.length;i++){
   const j=(h*N+points[i][2])*3;
   aligned[2*i]=c+X[j]*scale;aligned[2*i+1]=c-X[j+1]*scale;
  }
  for(const [k,a,b,u,d] of aux){
   aligned[2*k]=(1-u)*aligned[2*a]+u*aligned[2*b]+scale*dot(ctx.R[h][0],d);
   aligned[2*k+1]=(1-u)*aligned[2*a+1]+u*aligned[2*b+1]-scale*dot(ctx.R[h][1],d);
  }
  basis.push({p:aligned,m:ctx.M.subarray(h*S*S,(h+1)*S*S)});
 }
 // Is there still foreground within one pixel of each tracked corner?
 for(const frame of basis){
   const {p,m}=frame,vis=frame.vis=new Uint8Array(vertices.length);
   for(let j=0;j<vertices.length;j++){
     const x=Math.round(p[j*2]),y=Math.round(p[j*2+1]);
     if(!(x>=0&&x<S&&y>=0&&y<S))continue;
     for(let v=Math.max(y-1,0);v<=Math.min(y+1,S-1)&&!vis[j];v++)
       for(let u=Math.max(x-1,0);u<=Math.min(x+1,S-1);u++)if(m[v*S+u]){vis[j]=1;break}
   }
 }
 let usable=0,restored=0,removed=0;
 const grid=[[1/3,1/3],[.12,.12],[.76,.12],[.12,.76],[.44,.12],[.44,.44],[.12,.44]];
 function support(a,b,c0){
  let verified=0,prior=0,instant=0,cnt=0;
  for(let h=0;h<basis.length;h++){
   const {p,m}=basis[h],x=p[a*2],y=p[a*2+1],u=p[b*2]-x,v=p[b*2+1]-y,r=p[c0*2]-x,s=p[c0*2+1]-y;
   const area=v*r-u*s;
   if(!(area>0))continue;
   let sum=0;
   for(let j=0;j<grid.length;j++){
    const q=grid[j],i=Math.round(x+u*q[0]+r*q[1]),k=Math.round(y+v*q[0]+s*q[1]);
    if(i>=0&&k>=0&&i<S&&k<S&&m[k*S+i])sum++;
   }
   const vote=sum/grid.length;
   if(h===0)instant=vote;
   const w=Math.sqrt(area);
   if(h>0 && basis[h].vis[a]+basis[h].vis[b]+basis[h].vis[c0]===3){
     verified+=w;prior+=w*vote;
   }
   cnt++;
  }
  if(cnt>1)usable++;
  const now=basis[0].vis;
  const unreliable=now[a]+now[b]+now[c0]<2;
  const yes=instant>.5 || (unreliable && verified>0 && prior/verified>.5);
  if(yes&&instant<=.5)restored++;
  if(!yes&&instant>.5)removed++;
  return yes;
 }
 // Triangulate curve samples together with the unmodified source vertices.
 const rejected=[];for(const tri of triangulate(xy,S))if(support(...tri)){
  faces.push(tri);
  for(const k of tri)if(k>=points.length)attached.add(k)
 }
 else rejected.push(tri);return {rejected,t,vertices,faces,lines,keys,points,xy,bendCount,attached:attached.size,usable,restored,removed};
}
function obj(g){
 let text='# Offline local surface | zero-based input frame '+g.t+'\n';
 for(let i=0;i<g.vertices.length;i++){
  if(i<g.points.length)text+='# source_id '+g.points[i][2]+'\n';
  text+='v '+g.vertices[i].join(' ')+'\n';
 }
 text+='g Visible_surface\n';for(let f of g.faces)text+='f '+f.map(i=>i+1).join(' ')+'\n';
 text+='g Observation_lines\n';for(let l of g.lines)text+='l '+l.map(i=>i+1).join(' ')+'\n';
 return text;
}
function curves(ctx){
 return JSON.stringify({format:'Local curves 1',frames:ctx.T,sourceVertexCount:ctx.N,pixelsPerUnit:ctx.scale,rotations:ctx.R,edgesByFrame:ctx.edgeList.map(es=>es.map(k=>[Math.floor(k/ctx.N),k%ctx.N])),fitted:[...ctx.models].map(([k,d])=>({ids:[Math.floor(k/ctx.N),k%ctx.N],offset:d.map(v=>v/ctx.scale)})),metrics:ctx.stats});
}
