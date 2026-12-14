'use strict';
const $=id=>document.getElementById(id);
let token='',state=null,busy=false,points=[],smoothPoints=[],yaw=-.8,pitch=.36,zoom=1,drag=null,viewMode='orbit',autoOrbit=false,lastTick=0;
const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const names=['Base','Shoulder','Elbow','Wrist 1','Wrist 2','Wrist 3'];
const stages=[['Recovery','Moving to search pose','MoveIt plans and validates the route to your taught search pose.'],['Search','Searching','Only the base rotates. Marker and bottle observations can be remembered from separate views.'],['Confirm','Confirming targets','The robot stays still while target positions pass stability and freshness checks.'],['Return','Returning to bottle','Return to the remembered bottle view for a fresh pickup check.'],['Kitting','Pick and place','Align, grasp, lift, transfer, place and release using the taught upright recipe.'],['Home','Returning to search pose','After successful release and retreat, return to the search pose through MoveIt.']];
function pill(id,text,live){$(id).textContent=text;$(id).classList.toggle('live',live)}
function error(text){$('error').textContent=text;$('error').hidden=!text}
function render(s){
 state=s;token=s.token;const r=s.sensors,w=s.workflow;
 pill('connection','LOCAL / CONNECTED',true);pill('camera-status',r.camera_live?'LIVE RGB':'NO FRAMES',r.camera_live);pill('robot-status',r.joints_live?'LIVE JOINTS':'NO TELEMETRY',r.joints_live);
 const posture=r.posture;
 $('posture-label').textContent=posture&&posture.posture!=='unknown'?'Posture: '+posture.posture+' appearance':'Posture: unknown / observing';
 $('posture-detail').textContent=(posture?posture.reason+' · '+Math.min(posture.stable_frames||0,4)+'/4 frames':'Waiting for stationary overhead observations')+'. Appearance only; automatic grasp dispatch disabled.';
 $('phase').textContent=w.phase;$('metric-stage').textContent=w.phase;$('run-error').hidden=!w.error;$('error-summary').textContent=w.error||'';
 const seconds=Math.max(0,Math.floor(w.elapsed_s||0));$('elapsed').textContent=String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(seconds%60).padStart(2,'0');
 $('metric-profile').textContent=w.profile||'balanced';$('speed-profile').disabled=w.active;$('task-mode').disabled=w.active;$('run-id').textContent=w.run_id||'No run yet';
 $('start').disabled=!r.ready||w.active||busy;$('preview').disabled=!r.ready||w.active||busy;$('stop').disabled=!w.active;
 $('approve-scene').disabled=w.active||busy;
 $('approve-scene').textContent=s.scene_review?.saved?'Recheck workspace & model':'Confirm workspace & verify model';
 $('scene-check-status').textContent=s.scene_review?.saved?'Saved confirmation available. Live geometry is rechecked before motion.':'Confirmation needed once for this model. Press the workspace button when the model matches and the route is clear.';
 $('hover-start').disabled=!r.ready||w.active||busy||!s.capabilities?.lying_hover;$('hover-preview').disabled=$('hover-start').disabled;
 if($('task-mode').value==='auto'&&!s.capabilities?.automatic_posture_search){$('start').disabled=true;$('preview').disabled=true;error('Restart the NEXUS server to load automatic posture search before starting.');}
 const checks=[['Camera frames',r.camera_live],['Measured joints',r.joints_live],['External Control',r.signals.program===true],['Robot running',r.signals.robot_mode===7],['Safety normal / reduced',[1,2].includes(r.signals.safety_mode)]];
 if(!$('checks').childElementCount)checks.forEach(([label])=>{const row=document.createElement('div');row.className='check';const a=document.createElement('span'),b=document.createElement('span');a.textContent=label;row.append(a,b);$('checks').append(row)});
 checks.forEach(([,ok],i)=>{const value=$('checks').children[i].lastChild;value.textContent=ok?'CONNECTED':'WAITING';value.className=ok?'ok':''});
 if(!$('joints').childElementCount)names.forEach(name=>{const cell=document.createElement('div');cell.textContent=name;cell.append(document.createElement('strong'));$('joints').append(cell)});
 const angles=Object.values(r.joints_deg);names.forEach((_,i)=>{$('joints').children[i].lastChild.textContent=angles[i]===undefined?'—':angles[i].toFixed(1)+'°'});
 for(const [id,value] of [['age-camera',r.camera_age_ms],['age-joints',r.joint_age_ms],['age-io',r.io_age_ms]])$(id).textContent=value==null?'—':value.toFixed(0)+' ms';
 points=r.joints_live?r.points:[];if(!points.length)smoothPoints=[];
 renderTimeline(w);renderLog();
 window.NexusLying?.render(s);
 window.NexusTeach?.render(s);
 if($('task-mode').value==='lying'){$('start').disabled=true;$('preview').disabled=true;}
 const progress=[...w.log.matchAll(/marker=(True|False) bottle=(True|False)/g)].pop();
 $('marker').textContent=progress?(progress[1]==='True'?'Position confirmed':'Searching'):w.active?'Searching':'Awaiting mission';
 $('bottle').textContent=progress?(progress[2]==='True'?'Position confirmed':'Searching'):w.active?'Searching':'Awaiting mission';
 const perception=s.perception;
 if(perception){
  const confirmed=perception.confirmed_roles||[],counts=perception.counts||{};
  if(perception.reason)$('posture-detail').textContent='Search validation: '+perception.reason;
  if(perception.posture&&perception.posture!=='unknown')$('posture-label').textContent='Search posture candidate: '+perception.posture;
  $('marker').textContent=confirmed.includes('marker')?'Position confirmed':perception.decoded_ids.includes(0)?'ID 0 decoded · pose '+(counts.marker||0)+'/20':'Seeking ID 0';
  $('bottle').textContent=confirmed.includes('bottle')?'Position confirmed':perception.lying_candidates?'Lying cap candidate · pose '+(counts.bottle||0)+'/20':perception.upright_candidates?'Upright cap candidate · pose '+(counts.bottle||0)+'/20':'Seeking bottle';
 }
 $('camera').hidden=!r.camera_live;$('camera-empty').hidden=r.camera_live;
}
async function poll(){try{const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw Error('Dashboard unavailable');render(await response.json())}catch(e){pill('connection','DISCONNECTED',false);$('start').disabled=true;$('preview').disabled=true;error('Dashboard connection lost. Check the server; use the pendant to stop the robot if needed.')}finally{setTimeout(poll,350)}}
async function action(path){
 if(!token||busy)return false;
 if(path!=='/api/stop'&&$('task-mode').value==='auto'&&!state?.capabilities?.automatic_posture_search){error('Restart the NEXUS server to load automatic posture search.');return false;}
 if(path!=='/api/stop'&&$('task-mode').value==='lying'){error('Use the lying-bottle capture and preview controls below. Motion is not enabled for this study.');return false}
 if(path!=='/api/stop'&&(!state?.sensors.ready||state.workflow.active)){error('Fresh robot/camera feedback and an idle workflow are required.');return false}
 busy=true;error('');$('start').disabled=true;$('preview').disabled=true;
 try{const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':token},body:JSON.stringify({authorize_motion:path==='/api/start'||path==='/api/lying/hover',profile:$('speed-profile').value,task_mode:$('task-mode').value})});const result=await response.json();if(!response.ok)throw Error(result.error||'Action failed');return true}catch(e){error(e.message);return false}finally{busy=false}
}
$('approve-scene').onclick=async()=>{
 if(!token||busy||state?.workflow.active)return;
 busy=true;try{const response=await fetch('/api/scene/review',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':token},body:JSON.stringify({reviewed_scene:true,workspace_clear:true})});const result=await response.json();if(!response.ok)throw Error(result.error);$('scene-check-status').textContent='Checking the current model and collision states… see Activity for the result.';}catch(e){error(e.message)}finally{busy=false}
};
$('hover-start').onclick=()=>action('/api/lying/hover');$('hover-preview').onclick=()=>action('/api/lying/hover-preview');
$('start').onclick=()=>action('/api/start');$('preview').onclick=()=>action('/api/preview');$('stop').onclick=()=>action('/api/stop');
let loading=false;
setInterval(()=>{if(!state?.sensors.camera_live||loading||document.hidden)return;loading=true;const image=new Image();image.onload=()=>{$('camera').src=image.src;loading=false};image.onerror=()=>{loading=false};image.src='/api/camera.jpg?t='+Date.now()},140);
$('camera-expand').onclick=()=>{const panel=$('camera').parentElement;if(document.fullscreenElement)document.exitFullscreen();else if(panel.requestFullscreen)panel.requestFullscreen().catch(()=>error('Camera fullscreen is not available in this browser.'))};
function renderLog(){if(!state)return;const selection=window.getSelection();if(!$('follow-log').checked&&selection&&!selection.isCollapsed&&$('log').contains(selection.anchorNode))return;let text=state.workflow.log||'No mission started. Waiting for your command.';const filter=$('log-filter').value.toLowerCase();if(filter)text=text.split('\n').filter(line=>line.toLowerCase().includes(filter)).join('\n');if($('log').textContent!==text)$('log').textContent=text;if($('follow-log').checked)$('log').scrollTop=$('log').scrollHeight}
$('log-filter').oninput=renderLog;
function renderTimeline(w){
 if(!$('timeline').childElementCount)stages.forEach((stage,i)=>{const button=document.createElement('button');button.textContent=stage[0];button.dataset.step=String(i+1).padStart(2,'0');button.onclick=()=>{$('stage-title').textContent=stage[0];const events=(state?.workflow.events||[]).filter(e=>e.phase===stage[1]);$('stage-detail').textContent=stage[2]+'\n\n'+(events.length?events.map(e=>'Entered at '+e.elapsed_s+' seconds').join('\n'):'No recorded entry for this stage in the current run.');$('stage-dialog').showModal()};$('timeline').append(button)});
 let current=stages.findIndex(stage=>stage[1]===w.phase);if(w.phase==='Completed')current=stages.length;
 Array.from($('timeline').children).forEach((button,i)=>{button.className=i===current?'current':i<current?'done':'';button.setAttribute('aria-current',i===current?'step':'false')});
}
$('close-stage').onclick=()=>$('stage-dialog').close();
async function diagnostics(){const response=await fetch('/api/report',{cache:'no-store'});if(!response.ok)throw Error('Cannot retrieve report');return JSON.stringify(await response.json(),null,2)}
async function copyReport(){try{const text=await diagnostics();try{await navigator.clipboard.writeText(text);$('toast').textContent='Diagnostics copied. Paste them into the chat.'}catch(e){$('diagnostic-text').hidden=false;$('diagnostic-text').value=text;$('diagnostic-text').focus();$('diagnostic-text').select();$('toast').textContent='Diagnostics selected. Press Ctrl+C to copy.'}}catch(e){error(e.message)}}
$('copy-report').onclick=$('copy-error').onclick=copyReport;
$('download-report').onclick=async()=>{try{const text=await diagnostics(),url=URL.createObjectURL(new Blob([text],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='nexus-'+(state?.workflow.run_id||'diagnostics')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('toast').textContent='Diagnostic report downloaded.'}catch(e){error(e.message)}};
$('select-log').onclick=()=>{const range=document.createRange();range.selectNodeContents($('log'));const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);$('follow-log').checked=false;$('toast').textContent='Activity selected. Press Ctrl+C to copy.'};
/* Perspective joint-chain renderer. The display never sends robot commands. */
const canvas=$('robot'),ctx=canvas.getContext('2d');
function project(point){const [x,y,z]=point,w=canvas.width,h=canvas.height;if(viewMode==='top')return {x:w/2+x*620*zoom,y:h/2+y*620*zoom,d:z,s:1};if(viewMode==='side')return {x:w/2+x*620*zoom,y:h*.8-z*620*zoom,d:y,s:1};const a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw),depth=b*Math.cos(pitch)-(z-.25)*Math.sin(pitch),height=(z-.25)*Math.cos(pitch)+b*Math.sin(pitch),scale=3/(3+depth);return {x:w/2+a*620*zoom*scale,y:h*.55-height*620*zoom*scale,d:depth,s:scale}}
function line(a,b,color,width){ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function draw(){
 const w=canvas.width,h=canvas.height;ctx.clearRect(0,0,w,h);ctx.lineCap='round';ctx.lineJoin='round';
 for(let i=-6;i<=6;i++){const v=i*.1;line(project([-.65,v,0]),project([.65,v,0]),i===0?'#35677c':'#203448',i===0?1.3:.7);line(project([v,-.65,0]),project([v,.65,0]),i===0?'#35677c':'#203448',i===0?1.3:.7)}
 const origin=project([0,0,0]);ctx.setLineDash([4,7]);ctx.beginPath();for(let i=0;i<=80;i++){const p=project([.35*Math.cos(i*Math.PI/40),.35*Math.sin(i*Math.PI/40),0]);if(i===0)ctx.moveTo(p.x,p.y);else ctx.lineTo(p.x,p.y)}ctx.strokeStyle='#467b8a66';ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);
 for(const [point,label,color] of [[[.2,0,0],'X','#e58a9e'],[[0,.2,0],'Y','#89c6a7'],[[0,0,.2],'Z','#86b9ec']]){const p=project(point);line(origin,p,color,2);ctx.fillStyle=color;ctx.font='16px ui-monospace,monospace';ctx.textAlign='center';ctx.fillText(label,p.x+7,p.y-8)}
 if(!points.length){ctx.fillStyle='#7794ae';ctx.font='19px system-ui';ctx.textAlign='center';ctx.fillText('Awaiting measured joint state',w/2,h*.38);return}
 if(smoothPoints.length!==points.length||reducedMotion)smoothPoints=points.map(point=>point.slice());else smoothPoints=smoothPoints.map((p,i)=>p.map((v,j)=>v+(points[i][j]-v)*.2));
 const p=smoothPoints.map(project);
 if(viewMode==='orbit'){for(let i=1;i<smoothPoints.length;i++)line(project([smoothPoints[i-1][0],smoothPoints[i-1][1],0]),project([smoothPoints[i][0],smoothPoints[i][1],0]),'#050a1388',23*zoom)}
 const objects=[];
 for(let i=1;i<p.length;i++){if(Math.hypot(p[i].x-p[i-1].x,p[i].y-p[i-1].y)<2)continue;objects.push({kind:'link',a:p[i-1],b:p[i],d:(p[i].d+p[i-1].d)/2,index:i})}
 p.forEach((point,i)=>objects.push({kind:'joint',point,d:point.d,index:i}));objects.sort((a,b)=>b.d-a.d);
 for(const object of objects){if(object.kind==='link'){const a=object.a,b=object.b,thickness=(object.index<4?31:23)*zoom*(a.s+b.s)/2,dx=b.x-a.x,dy=b.y-a.y,length=Math.max(1,Math.hypot(dx,dy)),nx=-dy/length*thickness/2,ny=dx/length*thickness/2,gradient=ctx.createLinearGradient((a.x+b.x)/2+nx,(a.y+b.y)/2+ny,(a.x+b.x)/2-nx,(a.y+b.y)/2-ny);gradient.addColorStop(0,'#43536b');gradient.addColorStop(.3,'#c2cfe0');gradient.addColorStop(.53,'#e5edf7');gradient.addColorStop(.8,'#879bb4');gradient.addColorStop(1,'#35475f');line(a,b,'#050b1588',thickness+7);line(a,b,gradient,thickness);line({x:a.x+nx*.3,y:a.y+ny*.3},{x:b.x+nx*.3,y:b.y+ny*.3},'#f0f8ff66',2)}else{const a=object.point,r=(object.index===0?22:object.index===p.length-1?12:18)*zoom*a.s,g=ctx.createRadialGradient(a.x-r*.3,a.y-r*.4,1,a.x,a.y,r);g.addColorStop(0,'#c1f6ff');g.addColorStop(.25,'#71b7d1');g.addColorStop(.7,'#386e93');g.addColorStop(1,'#1a3a59');ctx.beginPath();ctx.arc(a.x,a.y,r,0,Math.PI*2);ctx.fillStyle=g;ctx.fill();ctx.strokeStyle='#0c1b2e';ctx.lineWidth=3;ctx.stroke();ctx.beginPath();ctx.arc(a.x,a.y,r*.65,0,Math.PI*2);ctx.strokeStyle='#8edff966';ctx.lineWidth=1;ctx.stroke()}}
 const tip=p[p.length-1];ctx.setLineDash([3,6]);line(tip,project([smoothPoints.at(-1)[0],smoothPoints.at(-1)[1],0]),'#6ce4f033',1);ctx.setLineDash([]);ctx.strokeStyle='#6ce4f0aa';ctx.lineWidth=1;ctx.beginPath();ctx.arc(tip.x,tip.y,22*zoom,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#a6e6f3';ctx.font='14px ui-monospace,monospace';ctx.textAlign='left';ctx.fillText('TOOL0',tip.x+29*zoom,tip.y-12);
}
function setView(mode){viewMode=mode;$('view-label').textContent=mode==='orbit'?'PERSPECTIVE':mode.toUpperCase();for(const candidate of ['orbit','top','side'])$('view-'+candidate).setAttribute('aria-pressed',candidate===mode?'true':'false')}
for(const mode of ['orbit','top','side'])$('view-'+mode).onclick=()=>setView(mode);
function toggleOrbit(){autoOrbit=!autoOrbit;setView('orbit');$('view-auto').setAttribute('aria-pressed',String(autoOrbit))}
$('view-auto').onclick=toggleOrbit;
function resetView(){yaw=-.8;pitch=.36;zoom=1;autoOrbit=false;$('view-auto').setAttribute('aria-pressed','false');setView('orbit')}
$('view-reset').onclick=resetView;
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];autoOrbit=false;$('view-auto').setAttribute('aria-pressed','false');canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(.08,Math.min(1.3,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];setView('orbit')}};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(1.8,zoom*Math.exp(-e.deltaY*.001)))},{passive:false});
function animate(t){if(!document.hidden&&t-lastTick>25){if(autoOrbit&&!reducedMotion)yaw+=.004;draw();lastTick=t}requestAnimationFrame(animate)}
/* Local assistant: explicit intent vocabulary, no arbitrary shell or joint motion. */
function reply(text,user=false){const message=document.createElement('div');message.className='chat-message'+(user?' user':'');message.textContent=text;$('chat-history').append(message);while($('chat-history').children.length>30)$('chat-history').firstChild.remove();$('chat-history').scrollTop=$('chat-history').scrollHeight;if(!user&&$('speak-replies').checked&&'speechSynthesis'in window){speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance(text))}return message}
async function command(text){
 if(!text.trim())return;reply(text,true);const intent=window.NexusCommands.parse(text);
 if(intent==='help')return reply('Try: system status, preview recovery, start mission, stop workflow, show camera, top view, side view, rotate view, reset view, efficient mode, or copy diagnostics. I recognise these workspace commands; I do not generate arbitrary robot movements.');
 if(intent==='status'){if(!state)return reply('Telemetry is not available yet.');return reply('Robot: '+(state.sensors.joints_live?'live':'no fresh joints')+'. Camera: '+(state.sensors.camera_live?'live':'no fresh frames')+'. Workflow: '+state.workflow.phase+'. '+(state.workflow.error||''))}
 if(intent==='prepare_start'){const message=reply('Mission prepared. Starting moves the robot through search, pickup, placement and return. Confirm an empty gripper, a clear route and an attended pendant before authorizing.');const button=document.createElement('button');button.textContent='Authorize & start mission';button.onclick=async()=>{button.disabled=true;reply(await action('/api/start')?'Mission request sent. Follow live feedback and keep the pendant ready.':'Mission was not started. Check the connection or readiness message.')};message.append(button);return}
 if(intent==='preview')return reply(await action('/api/preview')?'Recovery preview requested. No motion is authorized.':'Preview could not start. Check readiness or the error panel.');
 if(intent==='stop')return reply(await action('/api/stop')?'Cancellation requested. Confirm the robot stops; use the pendant if needed.':'Cancellation request failed. Use the pendant to stop the robot if needed.');
 if(intent==='camera'){$('camera').parentElement.scrollIntoView({block:'center',behavior:reducedMotion?'instant':'smooth'});return reply('Workspace camera is in view.')}
 if(['top','side','orbit'].includes(intent)){setView(intent);$('robot').scrollIntoView({block:'center',behavior:reducedMotion?'instant':'smooth'});return reply('Visualizer switched to '+intent+' view. The physical robot is unchanged.')}
 if(intent==='auto_orbit'){toggleOrbit();return reply(autoOrbit?'Visualizer auto orbit enabled.':'Visualizer auto orbit disabled.')}
 if(intent==='reset_view'){resetView();return reply('Robot visualizer reset.')}
 if(intent==='copy'){await copyReport();return reply('Diagnostics are ready to copy. Check the clipboard status below.')}
 if(['careful','balanced','efficient'].includes(intent)){if(state?.workflow.active)return reply('The profile stays fixed during an active mission. Stop or finish the run before changing it.');$('speed-profile').value=intent;return reply(intent.charAt(0).toUpperCase()+intent.slice(1)+' search profile selected for the next mission.')}
 return reply('I did not recognise that command. Try “help”. Robot motion is available only through the existing mission workflow.');
}
$('command-form').onsubmit=e=>{e.preventDefault();const input=$('command-input'),text=input.value;input.value='';command(text)};
for(const chip of document.querySelectorAll('[data-command]'))chip.onclick=()=>command(chip.dataset.command);
const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
if(Recognition){const recognition=new Recognition();recognition.lang='en-US';recognition.continuous=false;recognition.interimResults=false;recognition.onresult=e=>command(e.results[0][0].transcript);recognition.onerror=e=>reply('Voice input unavailable: '+e.error+'. You can type the same command.');recognition.onend=()=>{$('voice-command').classList.remove('listening');$('voice-command').textContent='Mic'};$('voice-command').onclick=()=>{try{recognition.start();$('voice-command').classList.add('listening');$('voice-command').textContent='Listening'}catch(e){recognition.stop()}}}else{$('voice-command').disabled=true;$('voice-command').title='Voice recognition is unavailable in this browser. Type your command instead.';$('voice-note').textContent='Voice recognition is unavailable in this browser. Type commands here. Motion requests always require an explicit click.'}
if(!('speechSynthesis'in window))$('speak-replies').disabled=true;
setView('orbit');reply('NEXUS online interface. I can show status, prepare a mission, and help inspect the workspace. What would you like to do?');poll();requestAnimationFrame(animate);
