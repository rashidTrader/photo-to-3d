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
  if(e.type==='error'||e.type==='done')window.__pause3d=false;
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
  st.trProj=trProjection();window.__pause3d=true;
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
// the same framing at higher resolution, kept to paint the photo onto the finished model, plus its outline
function trProjection(){
  const {cut,box}=st.cutout,side=Math.max(box[2],box[3])/0.85;
  const mk=(n,grey)=>{const c=document.createElement('canvas');c.width=c.height=n;const x=c.getContext('2d'),k=n/side;
    if(grey){x.fillStyle='rgb(128,128,128)';x.fillRect(0,0,n,n)}
    x.drawImage(cut,box[0],box[1],box[2],box[3],(n-box[2]*k)/2,(n-box[3]*k)/2,box[2]*k,box[3]*k);return c};
  const img=mk(1024,true),small=mk(256,false),d=small.getContext('2d').getImageData(0,0,256,256).data;
  return {img,px:d};
}
// TripoSR saw the photo from a camera 1.9 units away on its +x axis with a 40 degree view (checked against its renders)
const TR_DIST=1.9,TR_F=256/Math.tan(20*Math.PI/180);
function trPhoto(pos,nrm,col,nv,proj){
  const uv=new Float32Array(nv*2),w=new Float32Array(nv),U=new Float32Array(nv),V=new Float32Array(nv),dep=new Float32Array(nv);
  const N=64,zb=new Float32Array(N*N).fill(1e9),cell=i=>{const a=U[i]/512*N|0,b=V[i]/512*N|0;return a<0||b<0||a>=N||b>=N?-1:b*N+a};
  for(let i=0;i<nv;i++){const x=pos[i*3],y=pos[i*3+1],z=pos[i*3+2],d=TR_DIST-x;dep[i]=d;U[i]=256+TR_F*y/d;V[i]=256-TR_F*z/d;
    uv[i*2]=U[i]/512;uv[i*2+1]=1-V[i]/512;const c=cell(i);if(c>=0&&d<zb[c])zb[c]=d}
  const px=proj.px,sm=(a,b,t)=>{t=Math.min(1,Math.max(0,(t-a)/(b-a)));return t*t*(3-2*t)};
  const at=(i,k)=>{const a=Math.min(255,Math.max(0,U[i]/2|0)),b=Math.min(255,Math.max(0,V[i]/2|0));return px[(b*256+a)*4+k]};
  for(let i=0;i<nv;i++){
    const x=pos[i*3],y=pos[i*3+1],z=pos[i*3+2];let vx=TR_DIST-x,vy=-y,vz=-z;const l=Math.hypot(vx,vy,vz);
    // nrm is in TripoSR order here
    const facing=(nrm[i*3]*vx+nrm[i*3+1]*vy+nrm[i*3+2]*vz)/l,c=cell(i);
    const seen=c>=0&&dep[i]<=zb[c]+0.06;
    w[i]=seen?sm(0.15,0.5,facing)*sm(60,200,at(i,3)):0}
  // match TripoSR's colours to the photo's, so the back and sides blend with the painted front
  const mP=[0,0,0],mT=[0,0,0],sP=[0,0,0],sT=[0,0,0];let n=0;
  for(let i=0;i<nv;i++)if(w[i]>0.7){n++;for(let k=0;k<3;k++){const p=at(i,k)/255,t=col[i*3+k];mP[k]+=p;mT[k]+=t;sP[k]+=p*p;sT[k]+=t*t}}
  const out=new Float32Array(nv*4),baked=new Float32Array(nv*3),cl=v=>Math.min(1,Math.max(0,v));
  for(let k=0;k<3&&n>30;k++){mP[k]/=n;mT[k]/=n;sP[k]=Math.sqrt(Math.max(1e-6,sP[k]/n-mP[k]*mP[k]));sT[k]=Math.sqrt(Math.max(1e-6,sT[k]/n-mT[k]*mT[k]))}
  for(let i=0;i<nv;i++){for(let k=0;k<3;k++){let t=col[i*3+k];
      if(n>30)t=(t-mT[k])*Math.min(1.6,Math.max(0.6,sP[k]/sT[k]))+mP[k];
      const tl=Math.pow(cl(t),2.2),pl=Math.pow(at(i,k)/255,2.2);out[i*4+k]=tl;baked[i*3+k]=tl+(pl-tl)*w[i]}
    out[i*4+3]=w[i]}
  return {uv,col:out,baked,seen:n};
}
// photo where the camera saw the object, TripoSR's own colours elsewhere (alpha of the colour = how much photo)
function trMaterial(){
  const m=new THREE.MeshPhysicalMaterial({color:CLAY,roughness:0.6,side:THREE.DoubleSide});
  m.onBeforeCompile=sh=>{sh.fragmentShader=sh.fragmentShader.replace('#include <map_fragment>','').replace('#include <color_fragment>',
`#if defined(USE_MAP) && defined(USE_COLOR_ALPHA)
  diffuseColor.rgb *= mix(vColor.rgb, texture2D(map, vUv).rgb, vColor.a);
#elif defined(USE_COLOR_ALPHA)
  diffuseColor.rgb *= vColor.rgb;
#elif defined(USE_COLOR)
  diffuseColor.rgb *= vColor;
#elif defined(USE_MAP)
  diffuseColor *= texture2D(map, vUv);
#endif`)};
  m.customProgramCacheKey=()=>'triposr-photo';return m;
}
async function trLoad(e){
  const buf=await (await fetch(e.file+'?t='+Date.now())).arrayBuffer(),dv=new DataView(buf),nv=dv.getInt32(0,true),nf=dv.getInt32(4,true);
  const pos=new Float32Array(buf,8,nv*3),col=new Float32Array(buf,8+nv*12,nv*3),idx=new Uint32Array(buf,8+nv*24,nf*3);
  // TripoSR's axes to ours: its z is up and its x faces the camera, so (x, y, z) -> (y, z, x)
  // TripoSR's axes to ours: its z is up and its x faces the camera, so (x, y, z) -> (y, z, x)
  const p2=new Float32Array(nv*3);
  for(let i=0;i<nv;i++){p2[i*3]=pos[i*3+1];p2[i*3+1]=pos[i*3+2];p2[i*3+2]=pos[i*3]}
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(p2,3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx),1));g.computeVertexNormals();
  const n2=g.attributes.normal.array,nT=new Float32Array(nv*3);
  for(let i=0;i<nv;i++){nT[i*3]=n2[i*3+2];nT[i*3+1]=n2[i*3];nT[i*3+2]=n2[i*3+1]}
  const mesh=new THREE.Mesh(g,trMaterial());mesh.name='triposr';let photo=null,ph=null;
  if(st.trProj){ph=trPhoto(pos,nT,col,nv,st.trProj);
    g.setAttribute('uv',new THREE.BufferAttribute(ph.uv,2));g.setAttribute('color',new THREE.BufferAttribute(ph.col,4));
    photo=new THREE.CanvasTexture(st.trProj.img);photo.encoding=THREE.sRGBEncoding;photo.anisotropy=4;
    // files: plain colours per point (a viewer would multiply the photo and the colours)
    mesh.userData.exportSwap=()=>{const c=g.attributes.color,m=mesh.material.map;g.setAttribute('color',new THREE.BufferAttribute(ph.baked,3));mesh.material.map=null;
      return()=>{g.setAttribute('color',c);mesh.material.map=m}}}
  else{const c2=new Float32Array(nv*3);for(let i=0;i<nv*3;i++)c2[i]=Math.pow(Math.min(1,Math.max(0,col[i])),2.2);g.setAttribute('color',new THREE.BufferAttribute(c2,3))}
  st.kind='ai';st.object=st.cats&&st.cats[0]?st.cats[0].name.split(',')[0]:'object';$('obj').textContent=st.object;
  const r={object:st.object,parts:[]};st.recipe=r;st.orig={object:st.object,parts:[]};
  buildFromRecipe(r,{extras:[{name:'TripoSR model',mesh,hex:'#999999',mat:'fabric',vc:true,photo}]});
  $('stat').textContent=`TripoSR full 3D · ${nf.toLocaleString('en-US')} triangles · made on this phone in ${Math.round(e.ms/1000)} s`;
  $('trOut').textContent=photo?'Done. The front wears your photo; TripoSR made the back and sides. Turn it around.':'Done. Turn it around: TripoSR made the back and sides too.';
  step(4);paint();step(5);renderViews();
}
if(TR.on){trRefresh();{const last=Android.tripoLast?Android.tripoLast():'';if(last)$('trOut').textContent=`Last time TripoSR stopped while: ${last}. The phone most likely ran out of memory. This version uses much less; close other apps and start with Fast.`}$('aiOut').textContent='Building with Claude works on the claude.ai page; in the app, use phone AI or TripoSR.'}
