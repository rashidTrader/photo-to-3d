/* ---------- TripoSR full 3D (Android app only) ---------- */
const TR={on:!!(window.Android&&window.Android.tripoInfo)};
function trInfo(){try{return JSON.parse(Android.tripoInfo())}catch{return {ready:false,total:0,busy:false}}}
function trRefresh(){
  if(!TR.on)return;const i=trInfo();$('trCard').hidden=false;
  $('trDl').hidden=i.ready||i.busy;$('trDl').textContent=`Download TripoSR (${Math.round(i.total/1e6)} MB, once)`;
  $('trRun').disabled=!i.ready||!st.cutout||i.busy;
  if(!i.ready&&!i.busy&&!$('trOut').textContent)$('trOut').textContent='TripoSR needs a one-time download. Use Wi-Fi.';
}
const trBar=p=>{$('trBar').hidden=p==null;if(p!=null)$('trBar').firstElementChild.style.width=Math.round(p)+'%'};
window.__tripo=async e=>{
  if(e.type==='download'){trBar(e.got/e.total*100);$('trOut').textContent=`Downloading TripoSR… ${(e.got/1e6).toFixed(0)} of ${(e.total/1e6).toFixed(0)} MB. Keep the app open.`}
  else if(e.type==='downloaded'){trBar(null);$('trOut').textContent='TripoSR is ready on this phone.';trRefresh()}
  else if(e.type==='progress'){trBar(e.pct);$('trOut').textContent=e.text+'…';step(Math.min(4,e.stage))}
  else if(e.type==='error'){trBar(null);$('trOut').textContent=e.msg;trRefresh()}
  else if(e.type==='done'){trBar(null);try{await trLoad(e)}catch(err){$('trOut').textContent='Could not show the model: '+(err.message||err)}trRefresh()}
};
$('trDl').addEventListener('click',()=>{Android.tripoDownload();$('trDl').hidden=true;$('trOut').textContent='Starting the download…'});
$('trRun').addEventListener('click',()=>{
  if(!st.cutout){$('trOut').textContent='Choose a photo first.';return}
  st.run++;setSteps('tripo');step(0);trBar(1);
  $('trRun').disabled=true;$('trOut').textContent='Starting… this takes about a minute on a mid-range phone.';
  Android.tripoRun(trInput().split(',')[1],+$('trRes').value);
});
// TripoSR wants the object centred on grey, filling 85% of a 512 x 512 square
function trInput(){
  const {cut,box}=st.cutout,side=Math.max(box[2],box[3])/0.85,k=512/side;
  const c=document.createElement('canvas');c.width=c.height=512;const x=c.getContext('2d');
  x.fillStyle='rgb(128,128,128)';x.fillRect(0,0,512,512);
  x.drawImage(cut,box[0],box[1],box[2],box[3],(512-box[2]*k)/2,(512-box[3]*k)/2,box[2]*k,box[3]*k);
  return c.toDataURL('image/png');
}
async function trLoad(e){
  const buf=await (await fetch(e.file+'?t='+Date.now())).arrayBuffer(),dv=new DataView(buf),nv=dv.getInt32(0,true),nf=dv.getInt32(4,true);
  const pos=new Float32Array(buf,8,nv*3),col=new Float32Array(buf,8+nv*12,nv*3),idx=new Uint32Array(buf,8+nv*24,nf*3);
  // TripoSR's axes to ours: its z is up and its x faces the camera, so (x, y, z) -> (y, z, x)
  const p2=new Float32Array(nv*3),c2=new Float32Array(nv*3);
  for(let i=0;i<nv;i++){p2[i*3]=pos[i*3+1];p2[i*3+1]=pos[i*3+2];p2[i*3+2]=pos[i*3];for(let k=0;k<3;k++)c2[i*3+k]=Math.pow(Math.min(1,Math.max(0,col[i*3+k])),2.2)}
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(p2,3));g.setAttribute('color',new THREE.BufferAttribute(c2,3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx),1));g.computeVertexNormals();
  const mesh=new THREE.Mesh(g,new THREE.MeshPhysicalMaterial({color:CLAY,roughness:0.6,side:THREE.DoubleSide}));mesh.name='triposr';
  st.kind='ai';st.object=st.cats&&st.cats[0]?st.cats[0].name.split(',')[0]:'object';$('obj').textContent=st.object;
  const r={object:st.object,parts:[]};st.recipe=r;st.orig={object:st.object,parts:[]};
  buildFromRecipe(r,{extras:[{name:'TripoSR model',mesh,hex:'#999999',mat:'fabric',vc:true}]});
  $('stat').textContent=`TripoSR full 3D · ${nf.toLocaleString('en-US')} triangles · made on this phone in ${Math.round(e.ms/1000)} s`;
  $('trOut').textContent='Done. Turn it around: TripoSR made the back and sides too.';
  step(4);paint();step(5);renderViews();
}
if(TR.on){trRefresh();{const last=Android.tripoLast?Android.tripoLast():'';if(last)$('trOut').textContent=`Last time TripoSR stopped while: ${last}. The phone most likely ran out of memory. This version uses much less; close other apps and start with Fast.`}$('aiOut').textContent='Building with Claude works on the claude.ai page; in the app, use phone AI or TripoSR.'}
