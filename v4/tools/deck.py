"""Exactly ten 16:9 slides, filled from verdicts and figures; unmeasured stays unmeasured."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

FONT='Malgun Gothic'
INK=RGBColor(0x1F,0x29,0x37);MUTED=RGBColor(0x6B,0x72,0x80);BLUE=RGBColor(0x25,0x63,0xEB)


def describe(v):
    if 'ratio' in v: return f"{'≥' if v.get('lower_bound') else ''}{v['ratio']:.2f}배"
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
            t=s.shapes.add_textbox(Inches(5.4),Inches(3),Inches(7.5),Inches(1)).text_frame;t.text='미측정: 이 그림의 원시 결과가 없다.';t.paragraphs[0].runs[0].font.size=Pt(20);t.paragraphs[0].runs[0].font.name=FONT;t.paragraphs[0].runs[0].font.color.rgb=MUTED
        foot=s.shapes.add_textbox(Inches(.5),Inches(6.95),Inches(12.3),Inches(.4)).text_frame
        foot.text=f"{number}/10  ·  {identity.get('gpu','')}  ·  {identity.get('run','')}";foot.paragraphs[0].runs[0].font.size=Pt(11);foot.paragraphs[0].runs[0].font.name=FONT;foot.paragraphs[0].runs[0].font.color.rgb=MUTED
        if notes: s.notes_slide.notes_text_frame.text=notes
        return s
    v=summary['verdicts'];h=v['H-main'];per=[describe(x) for x in h['per_session']]
    conditions='256×256 · 20Hz/스트림 · 마감 10ms · 합성 입력'
    slide(1,'레이더 후보 검출의 처리 한계',['같은 검출 결과를 유지하며 10ms 안에 처리할 수 있는 입력 규모를 측정했습니다.','가설: 최적화 파이프라인이 기본 CUDA 구현 대비 처리 가능 스트림 수를 1.5배 이상 늘린다 (목표값).',f"결과: {h['label']} — 세션별 {', '.join(per) if per else '미측정'}",conditions],
          notes='관심 대상은 프레임의 파워 맵에서 후보를 추출하는 단계다. 검출 규칙은 고정하고, CUDA 실행 구성이 지속 처리 가능한 입력 수를 얼마나 바꾸는지 확인했다.')
    slide(2,'CA-CFAR와 구현 범위',['파워 맵 → 국소 합 → 임계 판정 → 후보 목록','CUT > c × Training 합','정수 합·정수 비교, CPU/GPU 동일 규약','N=144, 유효 CUT=59,536, 경계 폭=6 bin'],image='fig01_scene',
          notes='입력은 이미 생성된 Range-Doppler 파워 맵이며 이번 구현은 CFAR 후보 추출과 반환 단계다. 물리 센서를 구현하지 않았다.')
    slide(3,'검출 결과 검증',[f"합 불일치 {mismatches['sums']} / flag 불일치 {mismatches['flags']} / 후보 목록 불일치 {mismatches['lists']}",'이론 Pfa는 잡음 모델을, 셀별 비교는 구현을 검증한다.','근접 표적·비균질 배경은 fig03과 pd.csv에 있다.'],image='fig02_pfa',
          notes='이론 오경보율은 잡음 모델을 검증하고, CPU 기준과의 셀별 비교는 구현을 검증한다. Pd는 fig03 참고.')
    b=[f"{k}: {c['algorithm']} ({c['bx']},{c['by']}) · {c['output']} · S={c['streams']}" for k,c in stages.items()]
    slide(4,'비교군과 측정 기준',b+['SAT 생성 포함, Compact count 왕복 포함, queue 대기·drop 포함, 모든 비교군 Pinned·사전할당'],image='fig04_baseline_stages')
    slide(5,'Block 형상과 메모리 접근',[f"H1 {v['H1']['label']}: "+'; '.join(describe(x) for x in v['H1']['per_session']),'이론 occupancy는 측정 GPU utilization이 아니다.'],image='fig05_blocks')
    slide(6,'국소 합의 재사용과 SAT',[f"반경별 비율 감소 {v['H2_ratio_trend']['label']}: "+'; '.join(describe(x) for x in v['H2_ratio_trend']['per_session']),f"큰 반경 10% 개선 {v['H2_large_radius']['label']}: "+'; '.join(describe(x) for x in v['H2_large_radius']['per_session']),'교차는 시험 반경 사이의 구간으로만 읽는다.'],image='fig06_local_sum')
    slide(7,'후보 목록 반환 비용',[f"H3 {v['H3']['label']}: "+'; '.join(describe(x) for x in v['H3']['per_session']),'인공 flag microbenchmark이며 실제 장면 밀도를 세로선으로 표시했다.','count 왕복과 CPU 목록 생성 포함.'],image='fig07_compaction')
    slide(8,'프레임 중첩과 지연',[f"H4 {v['H4']['label']}: "+'; '.join(describe(x) for x in v['H4']['per_session']),'batch=1. 타임라인은 실측 Event 구간이다.'],image='fig08_overlap')
    slide(9,'마감 내 지속 처리 용량',[f"M* 비율 {', '.join(per) if per else '상한 미발견'}",'p95≤10ms, 미준수율≤1%, 60초 시험, 경계 3회 반복.','드롭과 실패를 전체 예정 프레임 분모에 포함.'],image='fig09_capacity')
    s=slide(10,'결론과 적용 범위',[conclusion])
    rows=[['가설','판정','세션별 값']]+[[k,x['label'],'; '.join(describe(i) for i in x['per_session'])] for k,x in v.items()]
    table(s,rows,Inches(.5),Inches(3.1),Inches(12.3),Inches(2.6))
    limit=s.shapes.add_textbox(Inches(.5),Inches(6.05),Inches(12.3),Inches(.8)).text_frame;limit.word_wrap=True
    limit.text='적용 범위: 합성 파워 맵과 고정된 CA-CFAR 계약, 이 GPU·60초 재생 조건의 관측 용량이다. 실제 센서의 상관 잡음·비균질 배경·차량 SoC 적용은 추가 검증이 필요하다.'
    limit.paragraphs[0].runs[0].font.size=Pt(14);limit.paragraphs[0].runs[0].font.name=FONT;limit.paragraphs[0].runs[0].font.color.rgb=MUTED
    if len(prs.slides)!=10: raise RuntimeError('Deck must have exactly ten slides')
    prs.save(path);return path
