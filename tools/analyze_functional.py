"""Recompute engineering and statistical Pfa findings without changing conditions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from functional import interval


def analyze(folder):
    rows=list(csv.DictReader((folder/'frames.csv').read_text().splitlines()))
    result=[]
    for condition in sorted({int(r['condition']) for r in rows}):
        group=[r for r in rows if int(r['condition'])==condition]
        first=group[0];item=dict(condition=condition,suite=first['suite'],training=int(first['training']),
                              design_pfa=float(first['pfa']),snr_db=first['snr_db'],frames=len(group),
                              clipping_count=sum(int(r['clipping_count']) for r in group),
                              candidate_disagreements=sum(int(r['candidate_disagreement']) for r in group))
        for kind in ('continuous','quantized'):
            values=[int(r[kind+'_count'])/int(r['valid_cuts']) if first['suite']=='pfa' else int(r[kind+'_pd']) for r in group]
            mean=sum(values)/len(values);ci=interval(values)
            item[kind]=dict(mean=mean,frame_bootstrap_ci95=ci)
            if first['suite']=='pfa':
                ratio=mean/item['design_pfa']
                item[kind].update(design_ratio=ratio,engineering_tolerance_pass=.85<=ratio<=1.15,
                                  theory_inside_ci=ci[0]<=item['design_pfa']<=ci[1])
            else:
                # Wilson interval complements the degenerate bootstrap at 0/200 or 200/200.
                n=len(values);z=1.95996398454;den=1+z*z/n
                center=(mean+z*z/(2*n))/den;half=z*((mean*(1-mean)/n+z*z/(4*n*n))**.5)/den
                item[kind]['wilson_ci95']=[max(0,center-half),min(1,center+half)]
        item['quantized_minus_continuous']=item['quantized']['mean']-item['continuous']['mean']
        result.append(item)
    return dict(source_sha256=hashlib.sha256((folder/'frames.csv').read_bytes()).hexdigest(),conditions=result,
                note='Engineering tolerance and theory inclusion in a confidence interval are distinct criteria; no post-hoc sample extension.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(analyze(a.folder),indent=2)+'\n')
