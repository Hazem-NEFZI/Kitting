/* Deliberately bounded command vocabulary. Speech never directly authorizes motion. */
(function(root){
 'use strict';
 function parse(text){
  var command=String(text||'').toLowerCase().replace(/[.,!?]/g,'').replace(/^jarvis\s*[:,]?\s*/,'').trim().replace(/\s+/g,' ');
  var rules=[
   [/^(help|what can i say|commands|what can you do)$/,'help'],
   [/^(status|system status|robot status|how is the robot)$/,'status'],
   [/^(preview|preview recovery|preview path|show the path)$/,'preview'],
   [/^(start|start mission|start search|start kitting|start workflow|run workflow|start search and pick and place)$/,'prepare_start'],
   [/^(stop|stop workflow|stop mission|cancel workflow|cancel mission)$/,'stop'],
   [/^(show camera|camera|show the camera|open camera)$/,'camera'],
   [/^(top view|show top view)$/,'top'],[/^(side view|show side view)$/,'side'],
   [/^(orbit view|show orbit view|perspective view)$/,'orbit'],
   [/^(rotate view|auto orbit)$/,'auto_orbit'],[/^(reset view|reset robot view)$/,'reset_view'],
   [/^(copy diagnostics|copy report|copy error)$/,'copy'],
   [/^(efficient mode|set speed efficient|efficient profile)$/,'efficient'],
   [/^(balanced mode|set speed balanced|balanced profile)$/,'balanced'],
   [/^(careful mode|set speed careful|careful profile)$/,'careful']
  ];
  for(var i=0;i<rules.length;i++)if(rules[i][0].test(command))return rules[i][1];
  return 'unknown';
 }
 root.NexusCommands=Object.freeze({parse:parse});
})(typeof window!=='undefined'?window:globalThis);
