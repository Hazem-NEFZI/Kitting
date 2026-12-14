/* One request per deliberate press. Never stream velocity or repeat held keys. */
(function(root){
 'use strict';
 const el=id=>document.getElementById(id),panel=el('teaching-panel');
 let state=null,pending=false,points={},lastMemory=0,refreshing=false,carrying=false;
 const axes=['x','y','z','rx','ry','rz'];
 function enabled(){return !!state?.sensors?.ready&&!state?.workflow?.active&&!pending&&el('teach-enabled').checked;}
 function controls(){
  const active=enabled();
  panel.querySelectorAll('[data-teach-axis],#teach-open,#teach-close,#teach-clear,#teach-goto,#teach-lift-10,#teach-lift-20,#teach-calibrate,#teach-lift-preview').forEach(button=>button.disabled=!active);
  el('teach-close').disabled=!active||!el('teach-aligned').checked;
  el('teach-clear').disabled=!active||!el('teach-empty').checked;
  el('teach-calibrate').disabled=!active||!el('teach-supported').checked;
  const destinationReady=active&&carrying&&!!points.lift&&el('teach-destination-confirm').checked;
  el('teach-destination-preview').disabled=!destinationReady;
  el('teach-destination-go').disabled=!destinationReady;
  el('teach-record').disabled=!state?.sensors?.ready||!!state?.workflow?.active||pending;
  el('teach-preview').disabled=el('teach-record').disabled||!points[el('teach-stage').value];
  el('teach-goto').disabled=!active||!points[el('teach-stage').value];
  el('teach-stop').disabled=!state?.workflow?.active&&!pending;
 }
 async function memory(){
  if(refreshing)return;refreshing=true;
  try{const response=await fetch('/api/teaching');const data=await response.json();if(!response.ok)throw Error(data.error||'Memory unavailable');
   points=data.points||{};carrying=data.gripper==='close_commanded_unverified'&&!!data.carry_geometry;el('teach-gripper').textContent='Gripper: '+(data.gripper||'unknown').replaceAll('_',' ')+(data.carry_geometry?' · supported model calibrated':'');
   const list=el('teach-points');list.replaceChildren();
   Object.entries(points).forEach(([name,point])=>{const row=document.createElement('span');row.className='teach-point';const p=point.grasp_base_m||[];row.textContent=name+' · '+p.map(v=>(v*1000).toFixed(1)).join(', ')+' mm';list.append(row);});
  }catch(error){el('teach-status').textContent=error.message;}finally{refreshing=false;controls();}
 }
 async function send(data){
  if(pending||state?.workflow?.active)return;
  if(data.execute&&!enabled())return;
  pending=true;controls();el('teach-status').textContent='Submitting one teaching action…';
  try{
   const response=await fetch('/api/teaching',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state?.token||''},body:JSON.stringify({...data,authorize_motion:data.execute===true})});
   const result=await response.json();if(!response.ok)throw Error(result.error||'Teaching action failed');
   el('teach-status').textContent='Action submitted. Wait for completion before the next adjustment; inspect Activity for the measured result.';
   if(state?.workflow)state.workflow.active=true;
  }catch(error){el('teach-status').textContent=error.message;}finally{pending=false;controls();}
 }
 function jog(axis,sign){
  if(!axes.includes(axis)||!enabled())return;
  const step=Number(el(axis.length===1?'teach-mm':'teach-deg').value)*sign;
  send({action:'jog',axis,step,execute:true});
 }
 panel.querySelectorAll('[data-teach-axis]').forEach(button=>button.addEventListener('click',()=>jog(button.dataset.teachAxis,Number(button.dataset.sign))));
 ['teach-enabled','teach-aligned','teach-empty','teach-supported','teach-stage','teach-destination-confirm'].forEach(id=>el(id).addEventListener('change',controls));
 el('teach-open').onclick=()=>{el('teach-empty').checked=false;el('teach-aligned').checked=false;send({action:'open',execute:true});};
 el('teach-close').onclick=()=>{const aligned=el('teach-aligned').checked;el('teach-empty').checked=false;el('teach-aligned').checked=false;send({action:'close',execute:true,alignment_confirmed:aligned});};
 el('teach-clear').onclick=()=>{const empty=el('teach-empty').checked;el('teach-empty').checked=false;send({action:'clear',execute:true,empty_confirmed:empty});};
 el('teach-record').onclick=()=>send({action:'record',stage:el('teach-stage').value,execute:false});
 el('teach-preview').onclick=()=>send({action:'goto',stage:el('teach-stage').value,execute:false});
 el('teach-goto').onclick=()=>send({action:'goto',stage:el('teach-stage').value,execute:true});
 el('teach-stop').onclick=async()=>{el('teach-enabled').checked=false;controls();try{await fetch('/api/stop',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state?.token||''},body:'{}'});}catch(error){el('teach-status').textContent='Stop request failed; use pendant Stop.';}};
 el('teach-calibrate').onclick=()=>{const supported=el('teach-supported').checked;el('teach-supported').checked=false;send({action:'calibrate',execute:true,supported_confirmed:supported});};
 el('teach-lift-preview').onclick=()=>send({action:'jog',axis:'z',step:10,execute:false});
 el('teach-lift-10').onclick=()=>send({action:'jog',axis:'z',step:10,execute:true});
 el('teach-lift-20').onclick=()=>send({action:'jog',axis:'z',step:20,execute:true});
 el('teach-destination-preview').onclick=()=>send({action:'destination',execute:false,destination_confirmed:el('teach-destination-confirm').checked});
 el('teach-destination-go').onclick=()=>send({action:'destination',execute:true,destination_confirmed:el('teach-destination-confirm').checked});
 el('teach-focus').onclick=()=>panel.focus();
 panel.addEventListener('keydown',event=>{
  if(event.repeat){event.preventDefault();return;}
  if(event.ctrlKey||event.altKey||event.metaKey||!enabled()||event.target!==panel)return;
  const keys={ArrowLeft:['x',-1],ArrowRight:['x',1],ArrowUp:['y',1],ArrowDown:['y',-1],PageUp:['z',1],PageDown:['z',-1]};
  if(keys[event.key]){event.preventDefault();jog(...keys[event.key]);}
 });
 function disarm(){el('teach-enabled').checked=false;el('teach-empty').checked=false;el('teach-aligned').checked=false;el('teach-supported').checked=false;el('teach-destination-confirm').checked=false;controls();}
 root.addEventListener('blur',disarm);document.addEventListener('visibilitychange',()=>{if(document.hidden)disarm();});
 root.NexusTeach={render(next){state=next;controls();if(Date.now()-lastMemory>1500&&!next.workflow.active){lastMemory=Date.now();memory();}}};
 controls();
})(window);
