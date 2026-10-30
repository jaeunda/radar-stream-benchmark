"""Exactly ten 16:9 slides, filled from verdicts and figures; unmeasured stays unmeasured."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

FONT='Calibri'
INK=RGBColor(0x1F,0x29,0x37);MUTED=RGBColor(0x6B,0x72,0x80);BLUE=RGBColor(0x25,0x63,0xEB)


def describe(v):
    if 'ratio' in v: return f"{'≥' if v.get('lower_bound') else ''}{v['ratio']:.2f}×"
    if 'median_reduction' in v: return f"Δ={v['median_reduction']*100:.1f}% [{v['ci95'][0]*100:.1f}, {v['ci95'][1]*100:.1f}]"
    if 'ratio_r18' in v: return f"r3 {v['ratio_r3']:.2f} → r18 {v['ratio_r18']:.2f}"
    return v.get('reason',v['status'])


def table(slide,rows,left,top,width,height,size=14):
    shape=slide.shapes.add_table(len(rows),len(rows[0]),left,top,width,height).table
    for r,row in enumerate(rows):
        for c,value in enumerate(row):
            cell=shape.cell(r,c);cell.text=str(value)
            for p in cell.text_frame.paragraphs:
                for run in p.runs: run.font.size=Pt(size);run.font.name=FONT


def build(path,figures,summary,conclusion,identity,mismatches,stages):
    prs=Presentation();prs.slide_width,prs.slide_height=Inches(13.333),Inches(7.5);blank=prs.slide_layouts[6];figures=Path(figures)
    def slide(number,title,bullets=(),image=None,notes=''):
        s=prs.slides.add_slide(blank)
        box=s.shapes.add_textbox(Inches(.5),Inches(.3),Inches(12.3),Inches(.9)).text_frame;box.text=title
        box.paragraphs[0].runs[0].font.size=Pt(32);box.paragraphs[0].runs[0].font.bold=True;box.paragraphs[0].runs[0].font.name=FONT;box.paragraphs[0].runs[0].font.color.rgb=INK
        width=Inches(12.3 if not image else 4.7)
        body=s.shapes.add_textbox(Inches(.5),Inches(1.35),width,Inches(5.2)).text_frame;body.word_wrap=True
        for i,text in enumerate(bullets):
            p=body.paragraphs[0] if i==0 else body.add_paragraph();run=p.add_run();run.text=text;run.font.size=Pt(20);run.font.name=FONT;run.font.color.rgb=INK;p.space_after=Pt(10)
        picture=figures/f'{image}.png' if image else None
        if picture and picture.exists():
            shown=s.shapes.add_picture(str(picture),Inches(5.4),Inches(1.35),width=Inches(7.5))
            if shown.height>Inches(5.5):  # Keep tall figures inside the slide and above the footer.
                ratio=Inches(5.5)/shown.height;shown.height=Inches(5.5);shown.width=int(shown.width*ratio)
        elif image:
            t=s.shapes.add_textbox(Inches(5.4),Inches(3),Inches(7.5),Inches(1)).text_frame;t.text='Not measured: this figure has no raw evidence.';t.paragraphs[0].runs[0].font.size=Pt(20);t.paragraphs[0].runs[0].font.name=FONT;t.paragraphs[0].runs[0].font.color.rgb=MUTED
        foot=s.shapes.add_textbox(Inches(.5),Inches(6.95),Inches(12.3),Inches(.4)).text_frame
        foot.text=f"{number}/10  ·  {identity.get('gpu','')}  ·  {identity.get('run','')}";foot.paragraphs[0].runs[0].font.size=Pt(11);foot.paragraphs[0].runs[0].font.name=FONT;foot.paragraphs[0].runs[0].font.color.rgb=MUTED
        if notes: s.notes_slide.notes_text_frame.text=notes
        return s
    v=summary['verdicts'];h=v['H-main'];per=[describe(x) for x in h['per_session']]
    join=lambda name:'; '.join(describe(x) for x in v[name]['per_session'])
    slide(1,'Processing limits of radar candidate detection',['We measured how much input fits inside 10 ms while detections stay identical.','Hypothesis (target): the optimized pipeline sustains at least 1.5× the baseline streams.',f"Result: {h['label']}; per session {', '.join(per) if per else 'not measured'}",'256×256, 20 Hz per stream, 10 ms deadline, synthetic input'],
          notes='The scope is candidate extraction from a power map. The detection rule is fixed; only the CUDA configuration changes.')
    slide(2,'CA-CFAR and scope',['Power map → local sum → threshold → candidate list','CUT > c × training sum','Integer sums and comparison; one rule on CPU and GPU','N=144, valid CUTs 59,536, border 6 bins'],image='fig01_scene',
          notes='Input is a prepared range-Doppler power map. Sensor capture, FFT and tracking are out of scope.')
    slide(3,'Is the output correct?',[f"Sum mismatches {mismatches['sums']}, flag mismatches {mismatches['flags']}, list mismatches {mismatches['lists']}",'Theory Pfa checks the noise model; cell comparison checks the code.','Near-target and step-background cases are in fig03 and pd.csv.'],image='fig02_pfa')
    b=[f"{k}: {c['algorithm']} ({c['bx']},{c['by']}), {c['output']}, S={c['streams']}" for k,c in stages.items()]
    slide(4,'Comparison ladder and boundaries',b+['Includes SAT preparation, count round trip, queue wait and drops; pinned, preallocated buffers from B0'],image='fig04_baseline_stages')
    slide(5,'Block shape and memory access',[f"H1 {v['H1']['label']}: {join('H1')}",'Occupancy is a calculation, not measured GPU utilization.'],image='fig05_blocks')
    slide(6,'Local-sum reuse and SAT',[f"Ratio falls with radius, {v['H2_ratio_trend']['label']}: {join('H2_ratio_trend')}",f"10% gain at large radius, {v['H2_large_radius']['label']}: {join('H2_large_radius')}",'Crossings are intervals between tested radii.'],image='fig06_local_sum')
    slide(7,'Cost of returning candidates',[f"H3 {v['H3']['label']}: {join('H3')}",'Artificial flags isolate the output stage; the dotted line is the real scene density.','Includes the count round trip and CPU list construction.'],image='fig07_compaction')
    slide(8,'Frame overlap and latency',[f"H4 {v['H4']['label']}: {join('H4')}",'Batch 1. The timeline shows measured Event intervals.'],image='fig08_overlap')
    slide(9,'Sustained capacity under the deadline',[f"M* ratio {', '.join(per) if per else 'boundary not found'}",'p95 ≤ 10 ms, misses ≤ 1%, 60 s cohorts, boundary repeated three times.','Drops and failures count against every scheduled frame.'],image='fig09_capacity')
    s=slide(10,'Conclusion and scope',[conclusion])
    rows=[['Hypothesis','Verdict','Per session']]+[[k,x['label'],'; '.join(describe(i) for i in x['per_session'])] for k,x in v.items()]
    table(s,rows,Inches(.5),Inches(3.1),Inches(12.3),Inches(2.6))
    limit=s.shapes.add_textbox(Inches(.5),Inches(6.05),Inches(12.3),Inches(.8)).text_frame;limit.word_wrap=True
    limit.text='Scope: synthetic power maps and a fixed CA-CFAR contract; capacity observed on this GPU over 60 s. Correlated sensor noise, real inhomogeneous backgrounds and vehicle SoCs need further validation.'
    limit.paragraphs[0].runs[0].font.size=Pt(14);limit.paragraphs[0].runs[0].font.name=FONT;limit.paragraphs[0].runs[0].font.color.rgb=MUTED
    if len(prs.slides)!=10: raise RuntimeError('Deck must have exactly ten slides')
    prs.save(path);return path
