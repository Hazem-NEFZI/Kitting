"""Offline engineering preview of exported collision primitives; no ROS."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def faces(component):
    transform=np.asarray(component['T_tool0_shape'])
    if component['primitive']=='box':
        dimensions=np.asarray(component['dimensions_m'])
        points=np.array(list(itertools.product(*[[-v/2,v/2] for v in dimensions])))
        groups=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
    else:
        height,radius=component['dimensions_m'];angle=np.linspace(0,2*np.pi,40,endpoint=False)
        points=np.array([[radius*np.cos(a),radius*np.sin(a),z] for z in [-height/2,height/2] for a in angle])
        groups=[list(range(40)),list(range(40,80))]+[[i,(i+1)%40,(i+1)%40+40,i+40] for i in range(40)]
    points=(points@transform[:3,:3].T+transform[:3,3])*1000
    return [points[indices] for indices in groups]


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=root/'tp_data/vision/search/generated_scene.json')
    parser.add_argument('--output',type=Path,default=root/'tp_data/vision/search/generated_scene_preview.png')
    args=parser.parse_args();model=json.loads(args.model.read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig=plt.figure(figsize=(13,6),constrained_layout=True)
    ax=fig.add_subplot(121,projection='3d')
    colors=['#4690b8','#e49d36','#8a79b1']
    labels=['Gripper: all-yaw envelope','D435 + connector reserve','Mount bridge proxy']
    for component,color,label in zip(model['attached'][0]['components'],colors,labels):
        collection=Poly3DCollection(faces(component),facecolor=color,edgecolor=color,alpha=.3,linewidth=.4)
        ax.add_collection3d(collection)
        # Proxy artists keep the legend independent of Matplotlib 3D internals.
        ax.plot([],[],[],color=color,lw=5,label=label)
    ax.scatter([0],[0],[0],color='black',s=25)
    ax.text(0,0,-12,'tool0 flange',fontsize=9)
    ax.set(xlim=(-140,110),ylim=(-110,110),zlim=(-45,180),
           xlabel='tool0 X (mm)',ylabel='tool0 Y (mm)',zlabel='tool0 Z (mm)',
           title='Mounted-tool collision model')
    ax.invert_zaxis();ax.view_init(elev=18,azim=-55);ax.set_box_aspect([1,1,.9])
    ax.legend(loc='upper left',bbox_to_anchor=(-.1,.98),fontsize=9)
    top=fig.add_subplot(122)
    radius=model['world'][0]['dimensions_m'][1]*1000
    measured=model['reported_dimensions_m']
    table_width=measured['table_width']*1000;table_depth=measured['table_depth']*1000
    first,second=np.asarray(measured['base_to_edges'])*1000
    top.add_patch(Circle((0,0),radius,facecolor='#d9eddf',edgecolor='#39865b',alpha=.7,label='Yaw-independent table envelope'))
    top.add_patch(Rectangle((-first,-second),table_depth,table_width,fill=False,edgecolor='#333333',linestyle='--',linewidth=1.5,label='Measured table, illustrative yaw'))
    top.scatter([0],[0],color='#243d59',s=65,label='Robot base centre')
    top.annotate(f'{first:.0f} mm to edge',xy=(-first,0),xytext=(90,-100),arrowprops=dict(arrowstyle='->'),fontsize=10)
    top.text(260,390,f'{table_depth:.0f} x {table_width:.0f} x {measured["table_thickness"]*1000:.0f} mm',ha='center',fontsize=11)
    top.text(0,-570,f'Collision radius: {radius:.0f} mm',ha='center',fontsize=11)
    top.set(xlim=(-800,800),ylim=(-800,800),aspect='equal',xlabel='Illustrative table axes (mm)',ylabel='mm',title='Conservative tabletop coverage')
    top.grid(alpha=.15);top.legend(loc='upper left',fontsize=8)
    fig.suptitle('Geometry preview - review against the physical assembly before approval',fontsize=14)
    fig.supxlabel('Nominal D435 housing + saved hand-eye transform. Mount/connector reserves are construction margins. Loose cables and obstacles are not modeled.',fontsize=9)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=170);plt.close(fig)
    print(args.output)


if __name__=='__main__':main()
