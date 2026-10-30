"""Compose a white README hero from the original vector figure and measured capacity.

Run with Python 3; standard library only. Original evidence is never modified.
"""
from pathlib import Path
import csv
import json
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'results/validation-v4-t4-20261030'
OUT = ROOT / 'docs/assets/results'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
verdict = json.loads((EVIDENCE / 'summary/session_verdicts.json').read_text())['verdicts']['H-main']
base, candidate = verdict['base'], verdict['candidate']
ratio = candidate / base
correctness = list(csv.DictReader((EVIDENCE / 'validation/533f349ef421/correctness.csv').open()))
mismatches = sum(int(row[key]) for row in correctness
                 for key in ('sum_mismatches', 'flag_mismatches', 'list_mismatches'))
root = ET.Element(f'{{{SVG}}}svg', {'width': '1600', 'height': '800', 'viewBox': '0 0 1600 800', 'role': 'img'})
ET.SubElement(root, f'{{{SVG}}}title').text = f'Radar Stream Benchmark: {ratio:.3f}× measured stream capacity on Tesla T4'
ET.SubElement(root, f'{{{SVG}}}desc').text = 'Original radar power-map scene with candidate detections beside measured baseline and optimized stream capacities. V4 pilot, 256 by 256 bins, 20 Hz per stream, p95 at most 10 ms and all-scheduled misses at most 1 percent.'
def rect(x,y,w,h,fill):
    ET.SubElement(root,f'{{{SVG}}}rect',dict(x=str(x),y=str(y),width=str(w),height=str(h),fill=fill))
def text(x,y,value,size=24,color='#475569',weight='400'):
    ET.SubElement(root,f'{{{SVG}}}text',{'x':str(x),'y':str(y),'font-family':'Arial, Helvetica, sans-serif','font-size':str(size),'fill':color,'font-weight':weight}).text=value
rect(0,0,1600,800,'#ffffff')
text(52,54,'RADAR STREAM BENCHMARK',20,'#111111','700')
text(52,105,'Identical detections. More streams.',40,'#0f172a','700')
scene=ET.parse(EVIDENCE/'figures/fig01_scene.svg').getroot()
scene.attrib.update(x='40',y='134',width='620',height='566')
root.append(scene)
text(760,185,'V4  /  TESLA T4',20,'#64748b','700')
text(748,338,f'{ratio:.3f}×',132,'#111111','700')
text(760,390,'measured stream capacity',32,'#0f172a')
text(760,478,str(base),52,'#64748b','700')
text(920,477,'→',48,'#94a3b8')
text(1020,478,str(candidate),52,'#0f172a','700')
text(760,515,'BASELINE',17,'#64748b','700')
text(1020,515,'OPTIMIZED',17,'#111111','700')
text(760,575,'Same ordered candidate lists',24,'#0f172a')
text(760,614,f'{mismatches:,} mismatches across {len(correctness):,} correctness rows',21)
text(760,661,'Measured pilot result · 30 Oct 2026',18,'#64748b')
rect(52,720,1496,1,'#e2e8f0')
text(52,763,'256 × 256 bins',22,'#0f172a','700')
text(390,763,'20 Hz / input stream',22,'#0f172a','700')
text(835,763,'p95 ≤ 10 ms',22,'#0f172a','700')
text(1190,763,'Miss rate ≤ 1%',22,'#0f172a','700')
OUT.mkdir(parents=True,exist_ok=True)
ET.ElementTree(root).write(OUT/'v4-t4-hero.svg',encoding='utf-8',xml_declaration=True)
print(OUT/'v4-t4-hero.svg')
