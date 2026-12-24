const fs=require('fs'),crypto=require('crypto');
const read=f=>{let a=fs.readFileSync(f);return a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength)};
async function test(id){
 const x=npy(read('input/xyz'+id+'.npy')),m=await observations(read('input/obs'+id+'.npz'));
 const hash=()=>crypto.createHash('sha256').update(Buffer.from(x.a.buffer)).digest('hex'),before=hash();
 const guide=fs.existsSync('input/links.json')?JSON.parse(fs.readFileSync('input/links.json','utf8')).frames:null;
 const ctx=await run(x,m,guide),f=fs.openSync('base'+id+'.bin','w');
 function save(arr){fs.writeSync(f,Buffer.from(arr.buffer))}
 for(let t=ctx.split;t<ctx.T;t++){
   let g=build(ctx,t,true);verifyGeometry(ctx,t,g);
   save(new Int32Array([t,g.vertices.length,g.faces.length,g.points.length,g.lines.length]));
   save(new Float64Array(g.vertices.flat()));save(new Int32Array(g.faces.flat()));
   save(new Int32Array(g.points.map(p=>p[2])));
   for(let a of g.lines) save(new Int32Array([a.length,...a]));
   save(new Int32Array([g.rejected.length,...g.rejected.flat()]));
 }
 fs.closeSync(f);if(hash()!==before)throw Error('Source changed');
 console.log(id,before,'verified')
}
test(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1})
