"""Draw conceptual research diagrams and check rendered text geometry.

Run: python tools/make_diagrams.py
Requires matplotlib; PNG and SVG exports go to docs/assets/diagrams.
All figures describe experimental contracts; none depicts measured performance.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/assets/diagrams'
INK, SECONDARY, MUTED = '#111111', '#444444', '#686868'
CARD, RAIL = '#F0F0F0', '#B5B5B5'
DIRECT, SHARED, SAT = '#64748B', '#2563EB', '#059669'
DPI = 120
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'path', 'svg.hashsalt': 'radar-stream-benchmark'})


@dataclass
class Label:
    artist: object
    region: tuple
    padding: float


class Diagram:
    def __init__(self, name, height, title, subtitle):
        self.name, self.width, self.height = name, 1800, height
        self.fig = plt.figure(figsize=(1800/DPI, height/DPI), dpi=DPI, facecolor='white')
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, 1800), ylim=(height, 0))
        self.ax.axis('off')
        self.labels = []
        self.text(40, 43, title, 23, weight='bold', align='left')
        self.text(40, 91, subtitle, 14, color=SECONDARY, align='left')

    def box(self, x, y, w, h, color=CARD):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=16',
                                        facecolor=color, edgecolor='none', zorder=1))
        return (x,y,w,h)

    def text(self, x, y, content, size=17, weight='normal', color=INK,
             align='center', region=None, padding=14):
        artist = self.ax.text(x,y,content,fontsize=size,fontweight=weight,color=color,
                              ha=align,va='center',linespacing=1.35,zorder=5)
        self.labels.append(Label(artist,region or (0,0,self.width,self.height),padding))

    def arrow(self, points, color=RAIL):
        for start, end in zip(points[:-2], points[1:-1]):
            self.ax.plot([start[0],end[0]],[start[1],end[1]], color=color,linewidth=1.7,zorder=2)
        self.ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                          mutation_scale=15,color=color,linewidth=1.7,zorder=2))

    def panel(self, bounds, tag, title, detail, accent=None):
        x,y,w,h=bounds
        self.box(*bounds)
        if accent:
            self.ax.add_patch(Rectangle((x+22,y+24),5,h-48,color=accent,linewidth=0))
        self.text(x+w/2,y+29,tag,11,weight='bold',color=accent or MUTED,region=bounds)
        self.text(x+w/2,y+h*.5,title,16,weight='bold',region=bounds)
        self.text(x+w/2,y+h*.79,detail,12,color=SECONDARY,region=bounds)

    def save(self):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        rendered=[]
        minimum=float('inf')
        for label in self.labels:
            extent=label.artist.get_window_extent(renderer)
            x,y,w,h=label.region
            a,b=self.ax.transData.transform((x,y)),self.ax.transData.transform((x+w,y+h))
            region=Bbox.from_extents(min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1]))
            clearance=min(extent.x0-region.x0,extent.y0-region.y0,
                          region.x1-extent.x1,region.y1-extent.y1)
            if clearance < label.padding:
                raise ValueError(f'{self.name}: text exceeds safe region: {label.artist.get_text()!r}; clearance={clearance:.1f}px')
            minimum=min(minimum,clearance)
            for previous, previous_text in rendered:
                if extent.overlaps(previous):
                    raise ValueError(f'{self.name}: overlapping text: {label.artist.get_text()!r} {extent.bounds} / {previous_text!r} {previous.bounds}')
            rendered.append((extent,label.artist.get_text()))
        exports={}
        for extension in ('png','svg'):
            path=OUT/f'{self.name}.{extension}'
            self.fig.savefig(path,dpi=DPI,facecolor='white',metadata={'Creator':'tools/make_diagrams.py', **({'Date':None} if extension == 'svg' else {})})
            if extension == 'svg':
                path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
            exports[extension]=hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(self.fig)
        return {'name':self.name,'width_px':self.width,'height_px':self.height,
                'text_count':len(self.labels),'text_overflow_count':0,'text_overlap_count':0,
                'minimum_clearance_px':round(minimum,2),'export_sha256':exports}


def pipeline():
    d=Diagram('pipeline',680,'One detection contract, independent optimization choices',
              'Planned comparison · prepared power map → identical ordered candidates on the host')
    d.panel((40,285,260,150),'INPUT','Power map','uint16 · row-major')
    methods=[(145,'Global Direct','Read each window',DIRECT),
             (300,'Shared Tile','Reuse a loaded halo',SHARED),
             (455,'SAT64','Prepare SAT + query',SAT)]
    for y,title,note,color in methods:
        d.panel((385,y,330,140),'LOCAL SUM',title,note,color)
        d.arrow([(300,360),(342,360),(342,y+70),(385,y+70)])
        d.arrow([(715,y+70),(752,y+70),(752,360),(790,360)])
    d.panel((790,285,240,150),'EXACT MATCH','Flags','Same integer rule')
    for y,title,note in [(205,'Full flags','D2H flags + CPU list'),(395,'GPU compaction','Scan + count + D2H list')]:
        d.panel((1110,y,335,145),'RETURN PATH',title,note)
        d.arrow([(1030,360),(1070,360),(1070,y+72.5),(1110,y+72.5)])
        d.arrow([(1445,y+72.5),(1482,y+72.5),(1482,360),(1520,360)])
    d.panel((1520,285,240,150),'OUTPUT','Host list','Ascending indices')
    d.text(40,632,'Current correctness paths: CPU reference and optional CUDA Direct. Other paths remain planned.',13,
           color=MUTED,align='left')
    return d.save()


def window():
    d=Diagram('cfar_window',730,'Which cells contribute to the training sum?',
              'Main operating point · guard radius g = 2 · training width t = 4 · outer radius r = 6')
    x0,y0,cell=90,158,36
    for y in range(13):
        for x in range(13):
            guard=4<=x<=8 and 4<=y<=8
            color='#E4E4E4' if guard else '#DBEAFE'
            if (x,y)==(6,6):color=INK
            d.ax.add_patch(Rectangle((x0+x*cell,y0+y*cell),cell,cell,facecolor=color,edgecolor='white',linewidth=1))
    d.text(x0+6.5*cell,y0+6.5*cell,'CUT',7.5,weight='bold',color='white',
           region=(x0+6*cell,y0+6*cell,cell,cell),padding=3)
    d.text(324,665,'13 × 13 outer window',16,weight='bold')
    for y,title,detail,color in [
        (158,'144 training cells','Outer square minus the 5 × 5 inner square.','#DBEAFE'),
        (318,'24 guard cells','Exclude the guard ring from the noise estimate.','#E4E4E4'),
        (478,'1 cell under test','Detect only when (cut << 32) > A × training_sum.',INK)]:
        b=d.box(680,y,1080,128)
        d.ax.add_patch(Rectangle((706,y+28),24,24,facecolor=color,edgecolor='none'))
        d.text(752,y+40,title,18,weight='bold',align='left',region=b)
        d.text(752,y+88,detail,15,color=SECONDARY,align='left',region=b)
    d.text(680,665,'Only complete windows are valid. Border flags remain zero.',15,color=SECONDARY,align='left')
    return d.save()


def questions():
    d=Diagram('hypothesis_chain',625,'From local GPU costs to sustainable stream capacity',
              'Hypotheses before measurement · fixed input, exact detections, batch = 1')
    items=[('H1','Does block shape\nimprove direct reads?','Equal 256-thread blocks','≥ 10% less detection time'),
           ('H2','When does reuse\nrepay preparation?','Direct / Shared / SAT64','Include all SAT preparation'),
           ('H3','When does compact\noutput repay its cost?','Same ordered host list','Include count observation'),
           ('H4','Does frame overlap\nincrease capacity?','One / two CUDA streams','≥ 1.1× stream capacity')]
    for i,(tag,title,condition,criterion) in enumerate(items):
        x=40+i*440
        b=d.box(x,155,400,330)
        d.text(x+200,192,tag,16,weight='bold',region=b)
        d.text(x+200,275,title,17,weight='bold',region=b)
        d.ax.plot([x+32,x+368],[340,340],color='#D0D0D0',linewidth=1)
        d.text(x+200,384,condition,14,color=SECONDARY,region=b)
        d.text(x+200,443,criterion,13,color=MUTED,region=b)
        if i<3:d.arrow([(x+408,320),(x+432,320)])
    b=d.box(40,520,1720,70,color='#E2E2E2')
    d.text(900,555,'H-main: ≥ 1.5× capacity · 20 Hz per stream · 10 ms deadline · identical detections',17,weight='bold',region=b)
    return d.save()


def measurement():
    d=Diagram('measurement_boundary',700,'Measure until the candidate list is usable on the host',
              'Conceptual sequence · boxes do not represent measured durations or overlap')
    items=[('01','Scheduled arrival','20 Hz per input stream'),
           ('02','Waiting queue','Up to 8 waiting frames'),
           ('03','Host dispatch','Pack + submit work'),
           ('04','GPU + transfers','Detect + return results'),
           ('05','Host list ready','Ordered candidates usable')]
    for i,(tag,title,note) in enumerate(items):
        x=40+i*348
        d.panel((x,185,328,180),tag,title,note)
        if i<4:d.arrow([(x+330,275),(x+346,275)])
    d.ax.plot([40,40,1760,1760],[410,432,432,410],color=INK,linewidth=1.6)
    d.text(900,475,'End-to-end latency = host-ready time − scheduled arrival time',19,weight='bold')
    b=d.box(40,540,840,112)
    d.text(460,576,'A load passes both criteria',17,weight='bold',region=b)
    d.text(460,620,'Completed-frame p95 ≤ 10 ms  ·  Total miss rate ≤ 1%',15,color=SECONDARY,region=b)
    b=d.box(910,540,850,112)
    d.text(1335,576,'Every scheduled frame is counted',17,weight='bold',region=b)
    d.text(1335,620,'Late completions + drops + failures are deadline misses.',15,color=SECONDARY,region=b)
    return d.save()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reports=[draw() for draw in (pipeline,window,questions,measurement)]
    audit={'status':'passed','renderer':'Matplotlib Agg','font':'DejaVu Sans',
           'checks':['Text stays inside its container with padding','No text bounding boxes overlap'],
           'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'diagrams':reports}
    (OUT/'layout_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
