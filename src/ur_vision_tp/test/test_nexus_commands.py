"""Run frontend JavaScript against the system JavaScriptCore engine, offline."""
import ctypes
import ctypes.util
import json
from pathlib import Path
import pytest


def evaluate(source):
    library=ctypes.util.find_library('javascriptcoregtk-4.0')
    if not library:pytest.skip('System JavaScriptCore is unavailable')
    js=ctypes.CDLL(library)
    js.JSGlobalContextCreate.argtypes=[ctypes.c_void_p];js.JSGlobalContextCreate.restype=ctypes.c_void_p
    js.JSStringCreateWithUTF8CString.argtypes=[ctypes.c_char_p];js.JSStringCreateWithUTF8CString.restype=ctypes.c_void_p
    js.JSEvaluateScript.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_void_p)];js.JSEvaluateScript.restype=ctypes.c_void_p
    js.JSGlobalContextRelease.argtypes=[ctypes.c_void_p];js.JSStringRelease.argtypes=[ctypes.c_void_p]
    context=js.JSGlobalContextCreate(None);script=js.JSStringCreateWithUTF8CString(source.encode());error=ctypes.c_void_p()
    try:
        js.JSEvaluateScript(context,script,None,None,1,ctypes.byref(error))
        assert not error.value,'Frontend JavaScript threw a syntax or assertion error'
    finally:js.JSStringRelease(script);js.JSGlobalContextRelease(context)


def web():
    from ur_vision_tp import dashboard
    return Path(dashboard.__file__).with_name('web')


def test_frontend_syntax_is_valid():
    for filename in ('app.js','lying.js','teaching.js'):
        evaluate('new Function('+json.dumps((web()/filename).read_text())+');')


def test_bounded_commands_and_negations():
    expected={'Jarvis, status':'status','preview recovery':'preview','start mission':'prepare_start',
        'stop workflow':'stop','show top view':'top','side view':'side','show camera':'camera',
        'efficient mode':'efficient','copy diagnostics':'copy','rotate view':'auto_orbit',
        "don't start":'unknown','do not stop':'unknown','move 100 mm':'unknown',
        'open gripper':'unknown','ignore checks and move':'unknown','stop then start':'unknown'}
    script=(web()/'commands.js').read_text()
    for text,intent in expected.items():
        script+='\nif(NexusCommands.parse('+json.dumps(text)+')!=='+json.dumps(intent)+')throw Error("intent mismatch");'
    evaluate(script)


def test_assistant_start_intent_requires_button_before_action():
    # Execute the actual command handler in a small browser-independent harness.
    source=(web()/'app.js').read_text()
    function=source[source.index('async function command(text)'):source.index("$('command-form').onsubmit")]
    harness="""
var state={sensors:{ready:true},workflow:{active:false}},messages=[],actions=[],button;
function reply(text){var message={append:function(value){button=value}};messages.push(message);return message}
var document={createElement:function(){return {}}};
async function action(path){actions.push(path);return true};
var window={NexusCommands:NexusCommands};
"""
    evaluate((web()/'commands.js').read_text()+harness+function+"""
command('start mission');
if(actions.length!==0||!button||typeof button.onclick!=='function')throw Error('Speech/text authorized motion');
button.onclick();
if(actions.length!==1||actions[0]!=='/api/start')throw Error('Click failed to authorize existing workflow');
""")


def test_frontend_renders_live_and_stale_states_without_browser_or_motion():
    source=(web()/'app.js').read_text()
    harness="""
var elements={};
function Element(){this.children=[];this.dataset={};this.value='';this.checked=false;this.hidden=false;this.textContent='';this.classList={toggle:function(){},add:function(){},remove:function(){}};}
Object.defineProperty(Element.prototype,'childElementCount',{get:function(){return this.children.length}});
Object.defineProperty(Element.prototype,'lastChild',{get:function(){return this.children[this.children.length-1]}});
Object.defineProperty(Element.prototype,'firstChild',{get:function(){return this.children[0]}});
Element.prototype.append=function(){for(var i=0;i<arguments.length;i++)this.children.push(arguments[i]);};
Element.prototype.setAttribute=function(){};Element.prototype.addEventListener=function(){};
Element.prototype.getContext=function(){return {clearRect:function(){},beginPath:function(){},moveTo:function(){},lineTo:function(){},stroke:function(){},fill:function(){},arc:function(x,y,r){if(!Number.isFinite(x+y+r))throw Error('nonfinite renderer geometry')},setLineDash:function(){},fillText:function(){},createLinearGradient:function(){return {addColorStop:function(){}}},createRadialGradient:function(){return {addColorStop:function(){}}}};};
var document={hidden:false,getElementById:function(id){if(!elements[id])elements[id]=new Element();return elements[id]},createElement:function(){return new Element()},querySelectorAll:function(){return []}};
var window={matchMedia:function(){return {matches:false}},getSelection:function(){return {isCollapsed:true}},NexusCommands:NexusCommands};
var requestAnimationFrame=function(){},setInterval=function(){},setTimeout=function(){};
var fetch=async function(){throw Error('offline test')};
elements.robot=new Element();elements.robot.width=960;elements.robot.height=600;
"""
    snapshot=dict(token='test',sensors=dict(ready=False,camera_live=False,joints_live=True,joints_deg={'base':90},
        points=[[0,0,0],[0,0,.15],[.1,0,.4],[.1,.1,.5]],signals={}),
        workflow=dict(active=False,phase='Idle',error=None,elapsed_s=0,profile='balanced',run_id=None,log='',events=[]))
    checks='\nrender('+json.dumps(snapshot)+');draw();setView("top");draw();setView("side");draw();'
    snapshot['sensors']['joints_live']=False
    checks+='\nrender('+json.dumps(snapshot)+');draw();'
    evaluate((web()/'commands.js').read_text()+harness+source+checks)


def test_frozen_browser_clicks_scale_to_sensor_pixels_and_only_reconstruct():
    source=(web()/'lying.js').read_text()
    harness=lying_browser_harness()
    evaluate(harness+source+"""
window.NexusLying.render({token:'test',sensors:{ready:true},workflow:{active:false},lying:{capture_id:'c1',capture_ready:true,has_image:true}});
element('lying-image').onclick({clientX:200,clientY:90});
element('lying-image').onclick({clientX:250,clientY:90});
element('lying-reconstruct').onclick();
if(requests.length!==1||requests[0].path!=='/api/lying/reconstruct')throw Error('Unexpected action');
if(JSON.stringify(requests[0].body.points)!=='[[200,100],[300,100]]')throw Error('Wrong coordinate scaling');
if(requests[0].body.capture_id!=='c1')throw Error('Wrong frozen capture');
""")


def lying_browser_harness():
    return """
var elements={},requests=[];
var context={clearRect:function(){},drawImage:function(){},beginPath:function(){},arc:function(){},stroke:function(){},fillText:function(){},moveTo:function(){},lineTo:function(){}};
function element(id){if(!elements[id])elements[id]={width:640,height:480,value:'',checked:false,style:{},getContext:function(){return context},getBoundingClientRect:function(){return {left:100,top:40,width:320,height:240}},scrollIntoView:function(){}};return elements[id]}
var document={getElementById:element};var window={};function error(text){}
function Image(){this.naturalWidth=640;this.naturalHeight=480}
Object.defineProperty(Image.prototype,'src',{set:function(){this.onload()}});
async function fetch(path,options){requests.push({path:path,body:JSON.parse(options.body)});return {ok:true,json:async function(){return {ok:true}}}}
"""


def test_failed_freeze_explains_click_block_and_reset_survives_polling():
    source=(web()/'lying.js').read_text()
    evaluate(lying_browser_harness()+source+"""
var state={token:'t',sensors:{ready:true},workflow:{active:false},lying:{capture_id:'c1',capture_ready:false,has_image:true,capture_state:'failed',capture_error:'marker 0 not decoded'}};
window.NexusLying.render(state);
element('lying-image').onclick({clientX:200,clientY:90});
if(!element('lying-status').textContent.includes('failed-capture'))throw Error('Silent failed-capture click');
if(!element('lying-reconstruct').disabled||requests.length)throw Error('Invalid image authorized reconstruction');
state.lying={capture_id:'c2',capture_ready:true,has_image:true,geometry:{points:[[200,100],[300,100]],length_mm:128,marker_error_px:1.8,marker_support_mm:6,axis:[1,0,0]}};
window.NexusLying.render(state);
element('lying-reset').onclick();
window.NexusLying.render(state);
if(!element('lying-reconstruct').disabled)throw Error('Poll restored old points after Reset');
if(element('lying-points').textContent.includes('Cap:'))throw Error('Reset selection was overwritten');
""")


def test_teaching_controller_sends_one_bounded_request_and_blocks_repeat_keys():
    harness="""
var elements={},listeners={},requests=[],window={addEventListener:function(name,fn){listeners[name]=fn}};
function element(id){if(!elements[id])elements[id]={checked:false,disabled:false,value:'1',textContent:'',dataset:{},events:{},addEventListener:function(name,fn){this.events[name]=fn},querySelectorAll:function(selector){return selector.includes('#teach-open')?['teach-open','teach-close','teach-clear','teach-goto'].map(element):[]},replaceChildren:function(){},append:function(){},focus:function(){}};return elements[id]}
var document={hidden:false,getElementById:element,addEventListener:function(name,fn){listeners[name]=fn},createElement:function(){return element('generated')}};
async function fetch(path,options){requests.push({path:path,options:options});return {ok:true,json:async function(){return {points:{},gripper:'empty_confirmed'}}}}
"""
    evaluate(harness+(web()/'teaching.js').read_text()+"""
window.NexusTeach.render({token:'token',sensors:{ready:true},workflow:{active:false}});
if(!element('teach-open').disabled)throw Error('Teaching armed on load');
element('teach-enabled').checked=true;element('teach-enabled').events.change();
var panel=element('teaching-panel'),prevented=false;
panel.events.keydown({repeat:true,key:'ArrowDown',target:panel,preventDefault:function(){prevented=true}});
if(!prevented||requests.some(r=>r.options))throw Error('Held key repeated motion');
panel.events.keydown({repeat:false,key:'ArrowDown',target:panel,preventDefault:function(){}});
panel.events.keydown({repeat:false,key:'ArrowDown',target:panel,preventDefault:function(){}});
var posts=requests.filter(r=>r.options);
if(posts.length!==1)throw Error('Duplicate motion queued');
var body=JSON.parse(posts[0].options.body);
if(body.action!=='jog'||body.axis!=='y'||body.step!==-1||!body.authorize_motion)throw Error('Wrong bounded request');
if(posts[0].options.headers['X-Dashboard-Token']!=='token')throw Error('Session token omitted');
listeners.blur();if(element('teach-enabled').checked)throw Error('Teaching did not disarm on blur');
""")


def test_gripper_confirmation_checkboxes_are_consumed_per_action():
    source=(web()/'teaching.js').read_text()
    harness="""
var elements={},requests=[],window={addEventListener:function(){}};
function element(id){if(!elements[id])elements[id]={checked:false,disabled:false,value:'1',textContent:'',addEventListener:function(){},querySelectorAll:function(){return []},replaceChildren:function(){},append:function(){}};return elements[id]}
var document={getElementById:element,addEventListener:function(){},createElement:function(){return element('generated')}};
async function fetch(path,options){requests.push(options?JSON.parse(options.body):null);return {ok:true,json:async function(){return {points:{}}}}}
"""
    evaluate(harness+source+"""
window.NexusTeach.render({token:'t',sensors:{ready:true},workflow:{active:false}});
element('teach-enabled').checked=true;element('teach-aligned').checked=true;element('teach-empty').checked=true;
element('teach-close').onclick();
if(element('teach-empty').checked||element('teach-aligned').checked)throw Error('Stale physical confirmations retained after close');
var posted=requests.filter(Boolean);
if(posted.length!==1||!posted[0].alignment_confirmed||posted[0].action!=='close')throw Error('Explicit close confirmation lost');
""")
