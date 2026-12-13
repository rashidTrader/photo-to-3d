/* ---------- diagnostics (Android app only): log each step so a crash can be traced ---------- */
if(window.Android&&Android.log){
  const L=t=>{try{Android.log(String(t).slice(0,300))}catch{}};
  window.addEventListener('error',e=>L('page error: '+(e.message||e)));
  window.addEventListener('unhandledrejection',e=>L('page error: '+((e.reason&&(e.reason.message||e.reason.code))||e.reason)));
  for(const id of ['phoneOut','stat','trOut','msg','aiOut','seeOut','sheetOut','learnOut']){
    const el=$(id);if(!el)continue;let prev='';
    new MutationObserver(()=>{const t=el.textContent.trim();if(t&&t!==prev&&!/Downloading TripoSR|Loading phone AI… [1-9]/.test(t)){prev=t;L(id+': '+t)}}).observe(el,{childList:true,characterData:true,subtree:true});
  }
  document.addEventListener('click',e=>{const b=e.target.closest('button,label.btn');if(b)L('tap: '+(b.textContent||b.id).trim().slice(0,40))},true);
  const txt=Android.diagText?Android.diagText():'';
  const lines=txt.split('\n').filter(Boolean);
  // show the log if the last session did not end cleanly: a crash, a stopped page or TripoSR, or simply no "app opened" after the last step
  const bad=/CRASH|stopped|went silent|error/i.test(lines.slice(-40).join('\n'));
  if(lines.length&&(bad||/#safe/.test(location.hash))){
    $('diag').hidden=false;$('diagTxt').textContent=lines.slice(-40).join('\n');
  }
  $('diagCopy').addEventListener('click',()=>{const ok=Android.diagCopy&&Android.diagCopy();$('diagCopy').textContent=ok?'Copied ✓':'Copy failed: take a screenshot'});
  $('diagClear').addEventListener('click',()=>{Android.diagClear();$('diag').hidden=true});
  $('diagShow').addEventListener('click',()=>{$('diag').hidden=false;$('diagTxt').textContent=(Android.diagText()||'(empty)').split('\n').slice(-60).join('\n')});
  if(/#safe/.test(location.hash)){$('usePhoneAI').checked=false;$('phoneOut').textContent='The page was restarted because the phone ran short of memory. Phone AI is off for now; tick it to try again.'}
}
