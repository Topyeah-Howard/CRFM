// Independent nearest-distance measurement on the exported polylines.
function verifyGeometry(ctx,t,g){
 let checked=0;
 const X=frameData(ctx,t).xyz;
 for(let j=0;j<g.points.length;j++)for(let a=0;a<3;a++){
   if(!Object.is(g.vertices[j][a],X[g.points[j][2]*3+a]))throw Error('Vertex mismatch');
   checked++;
 }
 for(let j=0;j<g.lines.length;j++){
  const p=g.lines[j];if(g.points[p[0]][2]*ctx.N+g.points[p.at(-1)][2]!==g.keys[j])throw Error('Endpoint mismatch');
 }
 return checked;
}
function distance2(p,a,b){
 let x=b[0]-a[0],y=b[1]-a[1],t=Math.max(0,Math.min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/(x*x+y*y||1)));
 return (p[0]-a[0]-t*x)**2+(p[1]-a[1]-t*y)**2;
}
function inspect(ctx){
 let n=0,D0=0,D1=0,checked=0,segments=0,better=0;
 const rows=['frame_zero_based,matched_samples,straight_sse,curve_sse,source_vertices,faces,observed_lines,bent_lines'];
 for(let t=ctx.split;t<ctx.T;t++){
  const obs=observe(ctx,t),g=build(ctx,t);
  checked+=verifyGeometry(ctx,t,g);segments+=g.lines.length;
  let a=0,b=0,m=0;
  for(let j=0;j<g.lines.length;j++){
   const key=g.keys[j];if(!ctx.models.has(key))continue;
   let r=obs.get(key),seq=g.lines[j].map(i=>g.xy[i]);
   for(let k=r.lo;k<=r.hi;k++){
    const p=r.path[k];a+=distance2(p,seq[0],seq.at(-1));let best=Infinity;
    for(let h=1;h<seq.length;h++)best=Math.min(best,distance2(p,seq[h-1],seq[h]));
    b+=best;m++;
   }
  }
  n+=m;D0+=a;D1+=b;better+=b<a;
  rows.push([t,m,a,b,g.points.length,g.faces.length,g.lines.length,g.bendCount].join(','));
 }
 return {checked,segments,better,n,dist0:Math.sqrt(D0/n),dist1:Math.sqrt(D1/n),csv:rows.join('\n')};
}
