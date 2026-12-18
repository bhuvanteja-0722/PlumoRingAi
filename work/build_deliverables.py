from pathlib import Path
import json, math, os
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle
from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from docx import Document
from docx.shared import Inches as DIn, Pt as DPt, RGBColor as DRGB
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'deliverables'; ART=OUT/'assets'; OUT.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
TEAM=[('Bhuvan Teja Ponakala','1BM24AD039'),('NM Vijeyendranath','1BM24AD028'),('Bavisetti Maheswar','1BM24AD011')]
themes=[
 ('01','AURELIA GOLD','gold / jade','Champagne titanium, jade pinstripe, twelve bezel-set crystals','#d5ad61','#203b32','crystal'),
 ('02','ONYX','graphite / silver','Dark ceramic-inspired body with cool brushed metal details','#aebbb7','#242c2b','halo'),
 ('03','DOOMSDAY','armor / emerald','Brushed armor, forest enamel channels and a mask-inspired micro crest','#7da17f','#244433','mask'),
 ('04','RED / BLACK','pure red / satin black','Satin black body, vivid red rails and precision-cut indices','#ed4548','#3e151a','rails'),
 ('05','ARCTIC','midnight / ice','Midnight blue with cool ice highlights and crisp light-catching edges','#60bafa','#173049','ice'),
 ('06','ROSE','blush / rose metal','Sculpted blush ceramic, rose-metal rails and restrained enamel detailing','#e9a6b7','#442a35','stone'),
 ('07','ATHENA','amethyst / rose gold','Split-band silhouette, rose-gold bridges, violet crest and faceted stones','#c982e8','#3b2051','gem'),
 ('08','BATMAN / DARK KNIGHT','black / gold','Matte black, gold rails and raised original bat-inspired emblem','#f0c544','#282315','bat')]
COLORS={'bg':'111714','panel':'1c2521','panel2':'222d28','line':'3a4841','text':'f3f2e9','muted':'b0b9b2','accent':'7dd0ba','gold':'d5ad61','warn':'f3c66b','pink':'dc9bb0'}

def metric(name): return json.load(open(ROOT/'models'/name))
sepsis=metric('physionet_sepsis_icu_baseline_metrics.json')
tolife=metric('pulmonary_feasibility_metrics.json')
osasud=metric('osasud_ppg_event_metrics.json')
aamos=metric('aamos_asthma_worsening_metrics.json')
bidmc=metric('bidmc_ppg_respiratory_rate_metrics.json')

def rgb(hex): return RGBColor.from_string(hex.lstrip('#').upper())

def make_ring_art(theme, idx):
    # A polished, stylized 3D ring rendering for presentation use (concept visualization).
    _,name,desc,_,accent,deep,motif=theme
    W,H=900,510; im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im)
    # soft halo
    halo=Image.new('RGBA',(W,H),(0,0,0,0)); hd=ImageDraw.Draw(halo)
    hd.ellipse((125,80,775,430),fill=tuple(bytes.fromhex(accent.lstrip('#'))+b'')+(40,))
    halo=halo.filter(ImageFilter.GaussianBlur(42)); im.alpha_composite(halo)
    # band is an extruded ellipse ring; layered dark underside and metallic top edge
    d.ellipse((155,111,745,417),fill=(13,18,16,255),outline=(245,245,235,95),width=3)
    d.ellipse((194,156,706,365),fill=(0,0,0,0),outline=(8,12,10,255),width=30)
    d.ellipse((155,103,745,394),outline=tuple(bytes.fromhex(deep.lstrip('#')))+(255,),width=66)
    # shine gradient bands via arc strokes
    d.arc((157,103,743,393),192,348,fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=24)
    d.arc((171,120,729,379),192,348,fill=(255,255,255,165),width=4)
    d.arc((157,103,743,393),12,168,fill=tuple(bytes.fromhex(accent.lstrip('#')))+(190,),width=8)
    # center badge and distinct theme element
    cx,cy=450,246
    if motif=='bat':
        points=[(cx,cy-30),(cx-13,cy-20),(cx-18,cy-8),(cx-43,cy-22),(cx-38,cy+2),(cx-60,cy-6),(cx-48,cy+25),(cx-27,cy+17),(cx,cy+40),(cx+27,cy+17),(cx+48,cy+25),(cx+60,cy-6),(cx+38,cy+2),(cx+43,cy-22),(cx+18,cy-8),(cx+13,cy-20)]
        d.ellipse((cx-88,cy-59,cx+88,cy+59),fill=tuple(bytes.fromhex(deep.lstrip('#')))+(255,),outline=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=5); d.polygon(points,fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,))
    elif motif=='mask':
        d.polygon([(cx,cy-56),(cx+45,cy-35),(cx+38,cy+27),(cx,cy+57),(cx-38,cy+27),(cx-45,cy-35)],fill=tuple(bytes.fromhex(deep.lstrip('#')))+(255,),outline=tuple(bytes.fromhex(accent.lstrip('#')))+(255,))
        d.line([(cx-25,cy-14),(cx-8,cy-7),(cx-4,cy+3),(cx+4,cy+3),(cx+8,cy-7),(cx+25,cy-14)],fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=7)
        d.line([(cx-18,cy+20),(cx+18,cy+20)],fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=6)
    elif motif in ('gem','stone','crystal','ice'):
        for ang in range(0,360,90 if motif=='gem' else 60):
            r=76 if motif=='gem' else 72
            x=cx+int(math.cos(math.radians(ang))*r); y=cy+int(math.sin(math.radians(ang))*r)
            rr=17 if motif=='gem' else 11
            pts=[(x,y-rr),(x+rr,y),(x,y+rr),(x-rr,y)]
            d.polygon(pts,fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),outline=(255,255,255,210))
        d.ellipse((cx-39,cy-39,cx+39,cy+39),fill=tuple(bytes.fromhex(deep.lstrip('#')))+(255,),outline=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=5)
        if motif=='gem': d.polygon([(cx,cy-34),(cx+23,cy-7),(cx+17,cy+24),(cx,cy+35),(cx-17,cy+24),(cx-23,cy-7)],fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),outline=(255,255,255,220))
    else:
        d.ellipse((cx-56,cy-56,cx+56,cy+56),fill=tuple(bytes.fromhex(deep.lstrip('#')))+(255,),outline=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),width=6)
        if motif=='crystal':
            d.polygon([(cx,cy-35),(cx+29,cy),(cx,cy+36),(cx-29,cy)],fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,),outline=(255,255,255,220))
        elif motif=='rails':
            for y in (cy-19,cy,cy+19): d.rounded_rectangle((cx-39,y-5,cx+39,y+5),radius=4,fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,))
        else: d.ellipse((cx-25,cy-25,cx+25,cy+25),fill=tuple(bytes.fromhex(accent.lstrip('#')))+(255,))
    p=ART/f'ring_{idx:02}.png'; im.save(p); return p
ringpaths=[ART/f'ring_{name}.png' for name in ['gold','onyx','doomsday','red','arctic','rose','athena','batman']]
# Use the actual WebGL renders captured from the running app; do not redraw the ring designs.
def make_theme_contact_sheet():
    sheet=Image.new('RGB',(1600,920),'#111714'); draw=ImageDraw.Draw(sheet)
    for i,(theme,path) in enumerate(zip(themes,ringpaths)):
        x=30+(i%4)*395; y=20+(i//4)*450
        im=Image.open(path).convert('RGB'); im.thumbnail((370,365))
        sheet.paste(im,(x,y))
        draw.text((x+8,y+374),theme[0]+'  '+theme[1],fill=tuple(bytes.fromhex(theme[4].lstrip('#'))),stroke_width=0)
        draw.text((x+8,y+400),theme[2],fill=(176,185,178))
    p=ART/'actual_theme_collection.png';sheet.save(p);return p


def chart_images():
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'text.color':'#f3f2e9','axes.labelcolor':'#b0b9b2','xtick.color':'#b0b9b2','ytick.color':'#b0b9b2','axes.edgecolor':'#3a4841','figure.facecolor':'#111714','axes.facecolor':'#111714'})
    # Task metrics deliberately separate: visuals must not imply a single leaderboard.
    fig,ax=plt.subplots(figsize=(8,3.4)); vals=[sepsis['test_roc_auc'],sepsis['test_average_precision'],tolife['models']['random_forest']['grouped_oof_roc_auc'],tolife['models']['random_forest']['grouped_oof_average_precision'],osasud['best_candidate_metrics']['roc_auc_equal_participant_weight'],osasud['best_candidate_metrics']['average_precision_equal_participant_weight']]
    labels=['ICU sepsis\nROC-AUC','ICU sepsis\nAvg precision','COPD flare\nROC-AUC','COPD flare\nAvg precision','Apnea window\nROC-AUC','Apnea window\nAvg precision']
    bars=ax.bar(range(6),vals,color=['#d5ad61','#d5ad61','#e27e73','#e27e73','#7dd0ba','#7dd0ba'],width=.63)
    ax.set_ylim(0,1);ax.set_ylabel('Metric value');ax.set_xticks(range(6),labels);ax.grid(axis='y',alpha=.17);ax.spines[['top','right']].set_visible(False)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+.022,f'{v:.3f}',ha='center',fontsize=9)
    fig.tight_layout();p=ART/'task_metrics.png';fig.savefig(p,dpi=190,transparent=False);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.3)); names=['Gold','Onyx','Doomsday','Red','Arctic','Rose','Athena','Batman']; y=list(range(8)); cols=['#d5ad61','#b4c1bd','#77a782','#ed4548','#60bafa','#e9a6b7','#c982e8','#f0c544']
    ax.barh(y,[1]*8,color=cols,height=.72);ax.set_yticks(y,names);ax.set_xlim(0,1.08);ax.set_xticks([]);ax.invert_yaxis();ax.spines[:].set_visible(False);ax.set_title('Eight distinct concept finishes',loc='left',pad=14,color='#f3f2e9',fontsize=14)
    for i in y: ax.text(.04,i,'Concept finish',va='center',color='#111714',weight='bold',fontsize=9)
    fig.tight_layout();p2=ART/'theme_spectrum.png';fig.savefig(p2,dpi=190);plt.close(fig)
    return p,p2
metrics_img,theme_img=chart_images()
theme_img=make_theme_contact_sheet()

def ppt_setup():
    p=Presentation();p.slide_width=Inches(13.333);p.slide_height=Inches(7.5);return p
def add_bg(slide,color=COLORS['bg']):
    shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(7.5));shape.fill.solid();shape.fill.fore_color.rgb=rgb(color);shape.line.fill.background()
    slide.shapes._spTree.remove(shape._element);slide.shapes._spTree.insert(2,shape._element)
def textbox(slide,text,x,y,w,h,size=18,color=COLORS['text'],bold=False,font='Aptos',align=PP_ALIGN.LEFT,margin=.02):
    sh=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(margin);tf.margin_top=tf.margin_bottom=Inches(margin)
    for i,line in enumerate(text.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.alignment=align;p.space_after=Pt(5)
        for r in p.runs:r.font.name=font;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(color)
    return sh
def rect(slide,x,y,w,h,fill=COLORS['panel'],line=COLORS['line'],radius=True):
    s=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));s.fill.solid();s.fill.fore_color.rgb=rgb(fill);s.line.color.rgb=rgb(line);s.line.width=Pt(1);return s
def base_slide(p,section,title,kicker=None,foot='PLUMORING AI  /  RESEARCH PROTOTYPE'):
    s=p.slides.add_slide(p.slide_layouts[6]);add_bg(s)
    textbox(s,section.upper(),.55,.26,8,.24,10,COLORS['accent'],True)
    textbox(s,title,.55,.58,12.1,.65,28,COLORS['text'],True)
    if kicker:textbox(s,kicker,.58,1.28,12,.47,12,COLORS['muted'])
    line=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(.55),Inches(7.11),Inches(12.22),Inches(.015));line.fill.solid();line.fill.fore_color.rgb=rgb(COLORS['line']);line.line.fill.background()
    textbox(s,foot,.55,7.17,10,.18,8,COLORS['muted'])
    textbox(s,f'{len(p.slides):02}',12.25,7.15,.5,.2,9,COLORS['muted'],align=PP_ALIGN.RIGHT)
    return s
def bullets(slide,items,x=.8,y=1.8,w=11.8,h=4.7,size=19,color=COLORS['text']):
    sh=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.clear();tf.word_wrap=True
    for i,item in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text='•  '+item;p.space_after=Pt(18);p.level=0
        for r in p.runs:r.font.name='Aptos';r.font.size=Pt(size);r.font.color.rgb=rgb(color)
    return sh
def add_theme_grid(slide,start=0,count=8,compact=False):
    # Four columns by two rows: each ring gets its own render, name and concise finish cues.
    for j in range(count):
        i=start+j;t=themes[i];col=j%4;row=j//4
        x=.58+col*3.16;y=1.65+row*2.48
        rect(slide,x,y,2.93,2.24,fill='19211e',line=COLORS['line'])
        slide.shapes.add_picture(str(ringpaths[i]),Inches(x+.22),Inches(y+.1),width=Inches(2.48),height=Inches(1.35))
        textbox(slide,t[0]+'  '+t[1],x+.18,y+1.49,2.65,.27,12,t[4],True)
        textbox(slide,t[2],x+.18,y+1.81,2.65,.22,9,COLORS['muted'])

def save_project_deck():
    p=ppt_setup()
    s=p.slides.add_slide(p.slide_layouts[6]);add_bg(s)
    textbox(s,'PLUMORING AI   /   CAPSTONE PROJECT',.75,.55,10,.3,12,COLORS['accent'],True)
    textbox(s,'A ring concept.\nA research workspace.\nA clear line between them.',.75,1.28,8.6,2.35,33,COLORS['text'],True)
    textbox(s,'Interactive pulmonary sensing concept and evidence review',.8,4.0,7.8,.5,18,COLORS['muted'])
    for i,n in enumerate(ringpaths):p.slides[0].shapes.add_picture(str(n),Inches(8.1+(i%2)*2.1),Inches(.65+(i//2)*1.48),width=Inches(2.35),height=Inches(1.28))
    textbox(s,'TEAM',.8,5.15,1,.25,10,COLORS['gold'],True)
    textbox(s,'\n'.join(f'{n}   /   {u}' for n,u in TEAM),.8,5.48,6.4,1.15,13,COLORS['text'])
    textbox(s,'Live local prototype  ·  http://127.0.0.1:5000',.8,6.7,8,.25,11,COLORS['muted'])
    s=base_slide(p,'01  /  Project overview','What PlumoRing AI is','A polished ring concept paired with a transparent research experience.')
    bullets(s,['A browser-based prototype for exploring a proposed wearable, its anatomy, and respiratory research evidence.','Eight visual ring finishes make the concept tangible; the ring renders are illustrative product concepts.','A separate research workspace compares public datasets and narrow retrospective tasks.','A text research assistant explains dataset context; it is not a clinical decision tool.','The site runs locally at 127.0.0.1:5000; local availability is not public production deployment.'])
    s=base_slide(p,'02  /  Need and opportunity','The problem we are exploring','Pulmonary signals are continuous, but available public evidence rarely connects ring data to confirmed disease outcomes.')
    bullets(s,['People may benefit from accessible, longitudinal views of pulse, motion, oxygen, and breathing trends.','Wrist, finger, bedside, and ICU sensors measure different signals and contexts.','Disease labels require reliable clinical confirmation and participant-level validation.','The project makes that gap visible instead of presenting unlike datasets as interchangeable.'])
    s=base_slide(p,'03  /  Product concept','How the experience works','A connected prototype flow: explore → inspect → learn → question.')
    for i,(title,desc) in enumerate([('01  Choose a finish','Eight ring themes, saved across views.'),('02  Explore anatomy','Interactive 3D body and ring assembly; illustrative geometry.'),('03  Review evidence','Study cards explain population, signals, outcome and limits.'),('04  Ask the assistant','Text-only research explanations; locally available reference mode.')]):
        x=.7+(i%2)*6.2;y=1.85+(i//2)*2.15;rect(s,x,y,5.7,1.65);textbox(s,title,x+.25,y+.22,5.1,.32,17,COLORS['accent'],True);textbox(s,desc,x+.25,y+.72,5.1,.65,14,COLORS['muted'])
    s=base_slide(p,'04  /  Design system','Eight finishes, one product family','Eight different finishes, emblems and surface details help the ring concept stand out at a glance.')
    add_theme_grid(s)
    s=base_slide(p,'05  /  Design details','Special editions have their own signature','Athena, Doomsday and Batman each use distinct sculptural details and raised emblem concepts.')
    for i in [2,6,7]:
        j=[2,6,7].index(i);x=.75+j*4.15
        rect(s,x,1.75,3.75,4.7,fill='19211e');s.shapes.add_picture(str(ringpaths[i]),Inches(x+.2),Inches(2.1),width=Inches(3.35),height=Inches(2.1));textbox(s,themes[i][1],x+.24,4.35,3.2,.35,16,themes[i][4],True);textbox(s,themes[i][3],x+.24,4.85,3.2,1.1,13,COLORS['muted'])
    s=base_slide(p,'06  /  Platform','What is implemented','The codebase provides a local web app, model routes, evidence cards and interactive 3D assets.')
    bullets(s,['Flask serves the application and local research APIs.','Interactive ring assembly supports finish selection, rotation, zoom and explode controls.','Anatomical heart and lung assets are educational illustrations, not patient imaging.','Research model inputs and output explanations are presented separately from ring concept pages.','Privacy reminder: use only de-identified research/example records in demonstrations.'])
    s=base_slide(p,'07  /  ICU experiment','A disease-related target—clearly bounded','Model 1 scores one hourly ICU chart row against the PhysioNet 2019 SepsisLabel early-warning window.')
    # Evidence metrics cards
    for j,(a,b) in enumerate([('40,336','patient records in training cohort'),('1.55M','hourly chart rows'),('80 / 20','patient-level train/test split'),('0.804','held-out ROC-AUC'),('0.0689','average precision'),('1.16%','positive-row prevalence')]):
        x=.65+(j%3)*4.15;y=1.85+(j//3)*1.55;rect(s,x,y,3.75,1.25);textbox(s,a,x+.2,y+.15,3.3,.42,23,COLORS['gold'],True);textbox(s,b,x+.2,y+.68,3.3,.36,12,COLORS['muted'])
    textbox(s,'Internal patient holdout only. Score is uncalibrated, not a probability, diagnosis, alert, treatment recommendation or ring result.',.8,5.35,11.7,.7,15,COLORS['warn'],True)
    s=base_slide(p,'08  /  Evidence','Different tasks, different evidence','These metrics belong to separate cohorts and targets; they are not directly comparable model rankings.')
    s.shapes.add_picture(str(metrics_img),Inches(.75),Inches(1.85),width=Inches(8.6),height=Inches(3.65))
    rect(s,9.55,2.0,3.0,3.45,fill='19211e');textbox(s,'Read with context',9.8,2.25,2.5,.35,16,COLORS['accent'],True);textbox(s,'ICU sepsis: internal split.\n\nCOPD flare: average precision 0.0169 vs prevalence 0.0182.\n\nSleep events: window detection in hospitalized stroke patients, not a diagnosis.',9.8,2.8,2.4,2.2,12,COLORS['muted'])
    s=base_slide(p,'09  /  Research learning','What worked—and what did not','Negative findings are useful: they show where evidence is too weak to support a feature.')
    bullets(s,['BIDMC PPG-only respiratory-rate estimate: 1.77 breaths/min participant-macro MAE on 53 ICU recordings; this estimates a vital sign, not disease.','HealthRing includes true ring PPG and motion but no pulmonary diagnosis labels; local recovery was partial: 29 participants, 3,497 windows.','TOLIFE COPD flare baseline did not exceed its no-skill average-precision reference.','COPD PPG cohort contains only six people; grouped performance was not dependable.','AAMOS asthma signal targets past-week medication change, not asthma diagnosis; sensitivity gate failed.'])
    s=base_slide(p,'10  /  Boundaries','What the project cannot claim','The prototype does not demonstrate that a ring detects, predicts or rules out disease.')
    bullets(s,['No validated ring-based pulmonary disease model is included.','ICU fields include hospital labs and monitored vitals; these are not wearable ring inputs.','Task labels differ: early sepsis window, COPD flare in known COPD, apnea event window, and breathing-rate estimation.','A low score cannot rule out disease; a high score cannot confirm it.','No patient should use this prototype to make care decisions.'])
    s=base_slide(p,'11  /  Practical value','How this can be useful','A research and design demonstrator that makes evidence, sensor limits and product assumptions discussable.')
    bullets(s,['For a classroom demonstration: show the 3D assembly and compare ring concept with the data currently available.','For researchers: quickly inspect dataset eligibility, split design, outcome definition and failure modes.','For future design: use the prototype to define hardware and data requirements before collecting ring studies.','For public understanding: show why a promising score is not the same thing as clinical accuracy.'])
    s=base_slide(p,'12  /  Roadmap','What would make the next study credible','Build the evidence chain in stages; do not jump from ICU labels to ring disease claims.')
    for j,(h,b) in enumerate([('01  Sensor validation','Bench-test PPG, temperature, motion, fit and signal quality.'),('02  Prospective cohort','Recruit diverse participants and collect ring plus reference measures over time.'),('03  Clinical outcomes','Use clinician-confirmed endpoints and transparent consent/governance.'),('04  Evaluation','Participant-separated and site-external tests, calibration, uncertainty and subgroup review.'),('05  Product review','Usability, safety, privacy, accessibility, regulatory and manufacturing readiness.')]):
        y=1.75+j*.91;rect(s,.8,y,11.75,.7,fill='19211e');textbox(s,h,1.05,y+.13,2.5,.35,13,COLORS['accent'],True);textbox(s,b,3.7,y+.12,8.5,.4,13,COLORS['muted'])
    s=base_slide(p,'13  /  Team','Project team','PlumoRing AI  /  project presentation')
    for i,(n,u) in enumerate(TEAM):
        y=1.9+i*1.15;rect(s,.9,y,11.5,.85);textbox(s,n,1.2,y+.2,6,.4,18,COLORS['text'],True);textbox(s,'USN  '+u,8.7,y+.22,3,.35,15,COLORS['accent'])
    s=base_slide(p,'14  /  Sources','Dataset and evidence sources','Reported figures are stored in the project metrics files and reproduce the analyses described in the repository.')
    bullets(s,['PhysioNet/CinC Challenge 2019, Sepsis dataset: physionet.org/content/challenge-2019/1.0.0/','TOLIFE Clinical Study A Health Indices v2.0: doi.org/10.5281/zenodo.23263785','OSASUD overnight PSG/PPG: doi.org/10.1038/s41597-022-01272-y','BIDMC PPG and Respiration: physionet.org/content/bidmc/1.0.0/','AAMOS-00 asthma cohort: see DATASET_PLAN.md for the paper and source record.','Local metrics: models/*_metrics.json; project detail: README.md, MODEL_INTEGRATION.md, DATASET_PLAN.md.'],size=15)
    s=base_slide(p,'15  /  Model mechanics','What happens between an ICU row and a score','The output is a dataset-label score from one timestamp, not a longitudinal patient diagnosis.')
    bullets(s,['Input schema: 26 PhysioNet chart fields, including vital signs, blood chemistry, demographics and ICU timing.','Missing values are handled using training-set medians; the interface reports how many entered fields were missing.','The saved baseline is histogram gradient boosting. Its target is SepsisLabel in the challenge early-warning interval.','The split groups patients: 32,263 train people and 8,073 held-out people; rows from one person do not cross the split.','The displayed output is uncalibrated. No threshold is approved for care, and no clinical alert is enabled.'],size=16)
    s=base_slide(p,'16  /  Portfolio','Research portfolio by question','Keeping tasks separate prevents a signal-estimation result from being mistaken for disease detection.')
    table_data=[('ICU sepsis','Hospital chart row → SepsisLabel early warning','0.804 ROC-AUC; internal split'),('COPD flare','Daily wearable-like indices → flare in known COPD','0.0169 AP vs 0.0182 prevalence; no-skill not beaten'),('BIDMC breathing rate','PPG waveform → manual respiratory-rate target','1.77 breaths/min participant-macro MAE'),('OSASUD event window','PPG → annotated apnea/hypopnea window','0.780 ROC-AUC; hospital event task'),('AAMOS asthma worsening','MiBand HR/activity → past-week OCS report','0.298 sensitivity at selected point; gate failed')]
    for j,(a,b,c) in enumerate(table_data):
        y=1.7+j*.91;rect(s,.8,y,11.75,.73,fill='19211e');textbox(s,a,1.05,y+.11,2.25,.42,13,COLORS['accent'],True);textbox(s,b,3.35,y+.1,4.4,.46,11,COLORS['text']);textbox(s,c,7.9,y+.1,4.3,.46,11,COLORS['muted'])
    s=base_slide(p,'17  /  Sensor reality','The ring and the datasets do not match yet','A sensor name is not enough: placement, hardware, sampling and reference labels all matter.')
    bullets(s,['Proposed optical PPG may support pulse waveform and heart-rate trends after hardware validation.','SpO₂ and respiratory rate are derived estimates; signal quality, placement, calibration and reference comparison are required.','Motion can contextualize activity and help identify artifact; it is not a pulmonary diagnosis signal.','Temperature and EDA are concept inputs whose accuracy and intended role remain to be validated.','ICU chart labs and clinical monitoring values cannot be re-labeled as measurements from a consumer ring.'],size=17)
    s=base_slide(p,'18  /  Demo workflow','A clear classroom demonstration','Five minutes that show the product concept and the evidence boundary together.')
    bullets(s,['Open the local app and choose a finish; note that the selected visual theme persists.','Rotate the ring, inspect the assembly and show Athena, Doomsday and Batman emblems.','Open Study Data and compare one positive and one negative feasibility result.','Enter only a de-identified example ICU chart row; explain what the SepsisLabel score means.','Close by naming the data needed next: long-wear ring streams, reference physiology and confirmed outcomes.'],size=17)
    s=base_slide(p,'19  /  Readiness','What is ready—and what is still research','A useful concept demonstration is not the same as product or clinical readiness.')
    rect(s,.8,1.8,5.65,4.5,fill='19211e');textbox(s,'READY TO DEMONSTRATE',1.1,2.05,4.9,.3,14,COLORS['accent'],True);bullets(s,['Local browser workflow','Eight ring concepts','3D assembly and anatomy','Dataset explanations','Reproducible retrospective metrics'],1.05,2.55,4.95,3.2,15)
    rect(s,6.85,1.8,5.65,4.5,fill='19211e');textbox(s,'NOT YET ESTABLISHED',7.15,2.05,4.9,.3,14,COLORS['warn'],True);bullets(s,['Ring sensor performance','Pulmonary disease accuracy','External hospital validation','Clinical calibration or cutoffs','Manufacturing or market demand'],7.1,2.55,4.95,3.2,15)
    p.save(OUT/'PlumoRingAI_Project_Deck.pptx')

def save_marketing_deck():
    p=ppt_setup()
    s=p.slides.add_slide(p.slide_layouts[6]);add_bg(s,'0e1311');textbox(s,'PLUMORING AI   /   CONCEPT COLLECTION',.7,.45,10,.3,11,COLORS['accent'],True)
    textbox(s,'A new language\nfor wearable health research.',.7,1.05,7.8,1.65,34,COLORS['text'],True)
    textbox(s,'Eight ring identities. One transparent research experience.',.75,3.05,6.9,.55,17,COLORS['muted'])
    s.shapes.add_picture(str(ringpaths[0]),Inches(7.4),Inches(1.15),width=Inches(5.3),height=Inches(3.15))
    textbox(s,'CONCEPT STAGE  /  RESEARCH PROTOTYPE',.75,6.2,6,.35,11,COLORS['gold'],True)
    textbox(s,'No medical claims. No validated ring disease detection.',.75,6.62,7,.3,12,COLORS['muted'])
    s=base_slide(p,'01  /  Collection','Eight ways to make it yours','A cohesive design collection with unique finishes, material cues and specialist emblems.')
    add_theme_grid(s)
    s=base_slide(p,'02  /  Signature editions','Distinctive by design','Athena, Doomsday and Batman concepts each have a raised sculptural signature.')
    for i in [6,2,7]:
        j=[6,2,7].index(i);x=.75+j*4.15;rect(s,x,1.75,3.75,4.7,fill='19211e');s.shapes.add_picture(str(ringpaths[i]),Inches(x+.2),Inches(2.05),width=Inches(3.35),height=Inches(2.25));textbox(s,themes[i][1],x+.24,4.42,3.2,.35,16,themes[i][4],True);textbox(s,themes[i][3],x+.24,4.95,3.1,1.1,13,COLORS['muted'])
    s=base_slide(p,'03  /  Brand experience','Explore the idea, not just the object','The concept pairs product storytelling with interactive anatomy and clear evidence notes.')
    bullets(s,['Rotate and inspect an illustrative 3D ring assembly.','Switch between eight saved visual themes.','Explore heart and lung anatomy as educational 3D illustrations.','Read research cards that state what is measured and what is not.'],size=19)
    s=base_slide(p,'04  /  Audience','Who might care about this concept','A research prototype designed for learning and discussion—not an available medical product.')
    for j,(h,b) in enumerate([('Students','Explore sensing concepts and model evidence.'),('Design teams','Discuss materials, form factors and interaction.'),('Research groups','Review public datasets and data gaps.'),('Educators','Demonstrate why validation matters.')]):
        x=.75+(j%2)*6.2;y=1.85+(j//2)*2.2;rect(s,x,y,5.65,1.65);textbox(s,h,x+.28,y+.23,4.9,.35,18,COLORS['accent'],True);textbox(s,b,x+.28,y+.77,4.9,.55,14,COLORS['muted'])
    s=base_slide(p,'05  /  Story','From concept to credible evidence','A responsible product story starts by saying what the current evidence can support.')
    bullets(s,['The ring design is a concept; no verified sensor hardware or ring pulmonary disease model is deployed.','Current disease-related model experiment uses ordinary ICU chart rows and the PhysioNet SepsisLabel target.','The dataset is not evidence that this ring measures or detects sepsis.','A future ring study needs paired ring streams, reference measurements and confirmed clinical outcomes.'],size=18)
    s=base_slide(p,'06  /  Visual collection','Eight finishes in a single family','Distinct materials and accents create a memorable collection while preserving one recognizable silhouette.')
    s.shapes.add_picture(str(theme_img),Inches(1.0),Inches(1.75),width=Inches(11.1),height=Inches(4.6))
    s=base_slide(p,'07  /  Differentiation','A design concept with research transparency','Visual appeal and evidence honesty can live in the same experience.')
    for j,(h,b) in enumerate([('3D exploration','Interactive assembly and anatomy scenes.'),('Theme personalization','Eight color/material identities saved across pages.'),('Evidence-first','Study records show sample, sensors, label and limitations.'),('Safety language','Uncalibrated scores are never framed as a diagnosis.')]):
        x=.75+j*3.1;rect(s,x,2,2.8,3.25,fill='19211e');textbox(s,h,x+.2,2.35,2.4,.65,15,COLORS['accent'],True);textbox(s,b,x+.2,3.25,2.35,1.25,13,COLORS['muted'])
    s=base_slide(p,'08  /  Responsible messaging','What we can say today','Use these words when presenting the concept.')
    rect(s,.8,1.8,5.65,3.65,fill='19211e');textbox(s,'SAY',1.1,2.05,4,.3,13,COLORS['accent'],True);bullets(s,['Interactive ring design concept','Research prototype','ICU dataset baseline','Exploratory task-specific results'],1.1,2.55,4.9,2.5,15)
    rect(s,6.85,1.8,5.65,3.65,fill='19211e');textbox(s,'DO NOT CLAIM',7.15,2.05,4,.3,13,COLORS['warn'],True);bullets(s,['Clinically validated','Detects disease from a ring','Personal risk probability','Ready for diagnosis or treatment'],7.15,2.55,4.9,2.5,15)
    s=base_slide(p,'09  /  Adoption path','A roadmap to a real product','Move from compelling concept to a validated, usable device through evidence gates.')
    bullets(s,['Prototype hardware and verify sensor performance.','Study comfort, fit, accessibility and day-to-day wear.','Run prospective, ethically reviewed data collection with reference devices.','Validate against confirmed outcomes in held-out sites and populations.','Review privacy, safety, regulatory pathway and manufacturing feasibility.'])
    s=base_slide(p,'10  /  Team','Created by','PlumoRing AI  /  concept showcase')
    for i,(n,u) in enumerate(TEAM):
        y=1.9+i*1.15;rect(s,.9,y,11.5,.85);textbox(s,n,1.2,y+.2,6,.4,18,COLORS['text'],True);textbox(s,'USN  '+u,8.7,y+.22,3,.35,15,COLORS['accent'])
    s=base_slide(p,'11  /  Contact and next step','A concept ready for research discussion','Local prototype: http://127.0.0.1:5000  /  Project source includes study definitions and analysis records.')
    bullets(s,['Invite feedback on the ring collection and interface.','Identify the most useful ring-compatible reference measures.','Plan a small, ethics-reviewed feasibility study before discussing disease detection.'],size=19)
    s=base_slide(p,'12  /  Sources','Evidence references','This marketing presentation describes a concept, not a product currently sold or clinically validated.')
    bullets(s,['PhysioNet/CinC Challenge 2019: physionet.org/content/challenge-2019/1.0.0/','TOLIFE study metrics and cohort details: project file models/pulmonary_feasibility_metrics.json','OSASUD PPG/PSG study: doi.org/10.1038/s41597-022-01272-y','BIDMC PPG: physionet.org/content/bidmc/1.0.0/','Full limitations and dataset records: README.md, DATASET_PLAN.md, MODEL_INTEGRATION.md.'],size=15)
    s=base_slide(p,'13  /  Audience and positioning','A research concept for curious, evidence-minded people','Positioning hypothesis for interviews—not a validated market finding.')
    bullets(s,['Primary early audience: students, educators, wearable-design teams and research groups exploring sensing concepts.','User need to explore: a clear way to understand wearable signals, device design and the strength of supporting evidence.','Brand promise: make wearable-health research tangible, beautiful and understandable.','Proof today: interactive design, explainable study context and transparent retrospective analysis records.','Proof still needed: user research, repeated wearability studies, ring-reference validation and prospective outcomes.'],size=17)
    s=base_slide(p,'14  /  Messaging','The message hierarchy','Lead with the experience, explain the evidence, state the boundary.')
    for j,(h,b) in enumerate([('01  See the concept','Eight distinct 3D ring identities and an explorable assembly.'),('02  Understand the research','Dataset cards state participants, sensor, target and result.'),('03  Trust the limits','ICU scores are not ring readings or diagnoses.'),('04  Imagine the next study','Invite feedback about comfort, sensors and evidence needs.')]):
        y=1.8+j*1.05;rect(s,.9,y,11.5,.82);textbox(s,h,1.2,y+.2,2.8,.35,14,COLORS['accent'],True);textbox(s,b,4.05,y+.17,7.9,.46,14,COLORS['muted'])
    s=base_slide(p,'15  /  Marketing activation','A realistic concept-showcase plan','Start with low-cost learning; do not imply a product is available to buy.')
    bullets(s,['Create a short 3D walkthrough: assemble, rotate, switch among all eight designs.','Use an evidence carousel: “what this dataset measured” paired with “what it cannot prove.”','Demonstrate the local research workspace in a classroom, design critique or research poster session.','Interview students, educators and wearable researchers about clarity, trust, appeal and accessibility.','Track qualified feedback and task completion; do not report interest as clinical benefit or market demand.'],size=17)
    s=base_slide(p,'16  /  Experience metrics','What to measure before promotion','Marketing evidence should reflect comprehension and usability, not health outcomes.')
    for j,(h,b) in enumerate([('Theme discovery','Can viewers name and distinguish the eight designs?'),('Message comprehension','Do they understand ICU data are not ring data?'),('Demo usability','Can they find the study source, target and limitation?'),('Trust and clarity','Do people understand what scores do and do not mean?')]):
        x=.75+(j%2)*6.2;y=1.8+(j//2)*2.2;rect(s,x,y,5.7,1.65);textbox(s,h,x+.25,y+.25,5.1,.35,16,COLORS['accent'],True);textbox(s,b,x+.25,y+.8,5.0,.55,14,COLORS['muted'])
    s=base_slide(p,'17  /  Commercial readiness','A transparent path to a stronger proposition','A marketing story should grow only when evidence and user research grow with it.')
    bullets(s,['Current status: student-built local prototype and concept renders.','Next: structured feedback sessions and a hardware feasibility specification.','Then: ethical pilot measuring ring signals against reference instruments during realistic wear.','Only later: prospectively validate a clearly defined outcome in external participants and sites.','Any future medical claim needs clinical, privacy, safety and regulatory review.'],size=17)
    p.save(OUT/'PlumoRingAI_Marketing_Deck.pptx')

def set_cell_shading(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr();shd=OxmlElement('w:shd');shd.set(qn('w:fill'),fill);tcPr.append(shd)
def set_cell_margins(cell,top=100,start=100,bottom=100,end=100):
    tc=cell._tc;tcPr=tc.get_or_add_tcPr();m=OxmlElement('w:tcMar')
    for n,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        e=OxmlElement('w:'+n);e.set(qn('w:w'),str(v));e.set(qn('w:type'),'dxa');m.append(e)
    tcPr.append(m)
def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr();e=OxmlElement('w:tblHeader');e.set(qn('w:val'),'true');trPr.append(e)
def set_font(run,size=12,bold=False,color='000000',italic=False):
    run.font.name='Times New Roman';run.font.size=DPt(size);run.font.bold=bold;run.font.italic=italic;run.font.color.rgb=DRGB.from_string(color)
    rpr=run._element.get_or_add_rPr();rf=rpr.rFonts
    if rf is None: rf=OxmlElement('w:rFonts');rpr.insert(0,rf)
    for a in ('ascii','hAnsi','cs','eastAsia'):rf.set(qn('w:'+a),'Times New Roman')
REPORT_CHAPTER='ES'; REPORT_SECTION='1'; REPORT_COUNTERS={}; REPORT_HEADING='Project overview'
def report_exhibit(d,kind,title,note):
    key=(kind,REPORT_CHAPTER,REPORT_SECTION);REPORT_COUNTERS[key]=REPORT_COUNTERS.get(key,0)+1
    import re
    title=re.sub(r'^\d+(?:\.\d+)*\.\s*','',title)
    label=f'{kind} {REPORT_CHAPTER}.{REPORT_SECTION}.{REPORT_COUNTERS[key]}. {title}'
    p=d.add_paragraph();p.paragraph_format.keep_with_next=True;p.paragraph_format.space_before=DPt(3);p.paragraph_format.space_after=DPt(2)
    r=p.add_run(label);set_font(r,9.5,True,'253C35')
    p=d.add_paragraph();p.paragraph_format.keep_together=True;p.paragraph_format.space_after=DPt(6)
    r=p.add_run('Note. '+note);set_font(r,9,color='555F58',italic=True)
def para(doc,text='',style=None,align=None,boldlead=None):
    p=doc.add_paragraph(style=style) if style else doc.add_paragraph()
    if align is not None:p.alignment=align
    p.paragraph_format.line_spacing=1.1;p.paragraph_format.space_after=DPt(6)
    if boldlead and text.startswith(boldlead):
        r=p.add_run(boldlead);set_font(r,12,True);r=p.add_run(text[len(boldlead):]);set_font(r)
    else:r=p.add_run(text);set_font(r)
    return p
def heading(doc,text,level=1):
    global REPORT_CHAPTER,REPORT_SECTION,REPORT_HEADING
    REPORT_HEADING=text
    import re
    if level==1:
        m=re.match(r'^(\d+)\.',text)
        REPORT_CHAPTER=m.group(1) if m else 'ES';REPORT_SECTION='1'
    elif level==2:
        m=re.match(r'^\d+\.(\d+)',text)
        REPORT_SECTION=m.group(1) if m else str(int(REPORT_SECTION)+1)
    p=doc.add_paragraph(style=f'Heading {level}');p.paragraph_format.keep_with_next=True;p.paragraph_format.space_before=DPt(12);p.paragraph_format.space_after=DPt(6)
    r=p.add_run(text);set_font(r,15 if level==1 else 13,True);return p
def table(doc,headers,rows,widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.style='Table Grid';t.autofit=False
    for j,h in enumerate(headers):
        c=t.rows[0].cells[j];c.text='';set_cell_shading(c,'253C35');set_cell_margins(c);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p=c.paragraphs[0];p.paragraph_format.space_after=DPt(0);r=p.add_run(h);set_font(r,10,True,'FFFFFF')
    set_repeat_table_header(t.rows[0])
    for ix,row in enumerate(rows):
        cells=t.add_row().cells
        trPr=t.rows[-1]._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trPr.append(cant)
        for j,v in enumerate(row):
            c=cells[j];c.text='';set_cell_margins(c);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if ix%2==1:set_cell_shading(c,'F1F4F2')
            p=c.paragraphs[0];p.paragraph_format.space_after=DPt(0);p.paragraph_format.line_spacing=1.0;r=p.add_run(str(v));set_font(r,9.5,color='202720')
    if widths:
        total=sum(widths);scale=min(1.0,6.92/total)
        for row in t.rows:
            for c,w in zip(row.cells,widths):c.width=DIn(w*scale)
    report_exhibit(doc,'Table',REPORT_HEADING,f'{len(rows)} data rows; summarizes {", ".join(headers)} for this section. Values and descriptions are drawn from the project analyses and interface records described in the report.')
    return t
def hyperlink(paragraph, text, url):
    rel_id=paragraph.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
    link=OxmlElement('w:hyperlink');link.set(qn('r:id'),rel_id)
    run=OxmlElement('w:r');props=OxmlElement('w:rPr')
    fonts=OxmlElement('w:rFonts');fonts.set(qn('w:ascii'),'Times New Roman');fonts.set(qn('w:hAnsi'),'Times New Roman');props.append(fonts)
    color=OxmlElement('w:color');color.set(qn('w:val'),'1A6659');props.append(color)
    underline=OxmlElement('w:u');underline.set(qn('w:val'),'single');props.append(underline)
    size=OxmlElement('w:sz');size.set(qn('w:val'),'20');props.append(size)
    run.append(props);txt=OxmlElement('w:t');txt.text=text;run.append(txt);link.append(run);paragraph._p.append(link)
def add_page_field(p):
    r=p.add_run();fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');r._r.addnext(fld)
def save_report():
    global REPORT_CHAPTER,REPORT_SECTION,REPORT_COUNTERS,REPORT_HEADING
    REPORT_CHAPTER='ES';REPORT_SECTION='1';REPORT_COUNTERS={};REPORT_HEADING='Project overview'
    d=Document();sec=d.sections[0];sec.top_margin=DIn(.72);sec.bottom_margin=DIn(.7);sec.left_margin=DIn(.78);sec.right_margin=DIn(.78)
    # Set every built-in paragraph style to Times New Roman and enforce requested alignment.
    for st in d.styles:
        if st.type==1:
            st.font.name='Times New Roman';st._element.rPr.rFonts.set(qn('w:ascii'),'Times New Roman');st._element.rPr.rFonts.set(qn('w:hAnsi'),'Times New Roman')
    d.styles['Normal'].font.size=DPt(12)
    d.styles['Normal'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    def centered(text,size=12,bold=False,color='000000',before=0,after=5):
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_before=DPt(before);p.paragraph_format.space_after=DPt(after)
        r=p.add_run(text);set_font(r,size,bold,color);return p
    def leftline(text,size=12,bold=False,after=6):
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.space_after=DPt(after);r=p.add_run(text);set_font(r,size,bold);return p
    def indexline(text,page,size=10):
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.space_after=DPt(5);p.paragraph_format.tab_stops.add_tab_stop(DIn(6.7),WD_TAB_ALIGNMENT.RIGHT)
        r=p.add_run(f'{text}\t{page}');set_font(r,size);return p
    title='PlumoRing AI: Interactive Smart-Ring Concept and Respiratory Research Workspace'
    # University-format front sheet adapted from the supplied department template.
    centered('VISVESVARAYA TECHNOLOGICAL UNIVERSITY',16,True,'253C35',22)
    centered('“Jnana Sangama”, Belagavi – 590018',11,False,'47524B')
    centered('DEEP LEARNING MINI PROJECT REPORT',17,True,'000000',24)
    centered('ON',12,True,before=10)
    centered(title,17,True,'253C35',10,after=10)
    d.add_picture(str(ringpaths[0]),width=DIn(3.2));d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=para(d,'Figure 1.1.1. Aurelia Gold concept render from the application. Illustrative design only; not validated hardware.',align=WD_ALIGN_PARAGRAPH.CENTER)
    for r in p.runs:set_font(r,9,color='555F58',italic=True)
    centered('Submitted in partial fulfilment of the requirements for the V Semester',11,False,before=7)
    centered('Bachelor of Engineering in Artificial Intelligence and Data Science',11)
    centered('Submitted by',12,True,'253C35',9,after=5)
    for n,u in TEAM:centered(f'{n}     USN {u}',11)
    centered('Under the guidance of',11,True,'253C35',7)
    centered('Shruthi K R',12,True);centered('Assistant Professor, Department of AI & DS',10)
    centered('2026–2027',11,True,before=8)
    centered('DEPARTMENT OF ARTIFICIAL INTELLIGENCE & DATA SCIENCE',12,True,'253C35',10)
    centered('BMS College of Engineering',12,True)
    centered('Bull Temple Road, Basavanagudi, Bengaluru – 560019',10)
    d.add_page_break()
    # Certificate: preserve the supplied format while leaving real signature spaces blank.
    centered('BMS COLLEGE OF ENGINEERING',15,True,'253C35',18)
    centered('Bull Temple Road, Basavanagudi, Bengaluru – 560019',10)
    centered('(Autonomous Institute under Visvesvaraya Technological University, Belagavi; approved by AICTE)',9)
    centered('Department of Artificial Intelligence & Data Science',11,True,before=8)
    centered('CERTIFICATE',17,True,before=24,after=18)
    p=para(d,f'Certified that the mini project entitled “{title}”, carried out by {", ".join(n for n,_ in TEAM)}, bonafide students of BMS College of Engineering, is submitted in partial fulfilment of the requirements for the Bachelor of Engineering in Artificial Intelligence and Data Science of Visvesvaraya Technological University during the academic year 2026–2027. The project report is submitted for academic evaluation.')
    p.paragraph_format.space_before=DPt(12);p.paragraph_format.space_after=DPt(65)
    sig=d.add_table(rows=2,cols=2);sig.alignment=WD_TABLE_ALIGNMENT.CENTER;sig.autofit=False
    sigPr=sig._tbl.tblPr;layout=OxmlElement('w:tblLayout');layout.set(qn('w:type'),'fixed');sigPr.append(layout)
    for j,(name,role) in enumerate([('Shruthi K R','Assistant Professor, Guide'),('Dr. Seemanthini K','Professor & Head, Department of AI & DS')]):
        for ri in range(2):
            cell=sig.cell(ri,j);cell.width=DIn(3.05);set_cell_margins(cell,80,100,80,100)
            for pi,p in enumerate(cell.paragraphs):
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=DPt(3)
                if ri==0:
                    text='\n\nSignature: ______________________'
                else:
                    text=f'{name}\n{role}\nBMSCE, Bengaluru'
                r=p.add_run(text);set_font(r,9.5,ri==1)
        sig.columns[j].width=DIn(3.05)
    d.add_page_break()
    heading(d,'DECLARATION',1)
    para(d,f'We, the undersigned students of the V Semester, Department of Artificial Intelligence & Data Science, BMS College of Engineering, declare that the mini project entitled “{title}” is our academic work. The sources, datasets, software and prior research used in the project are identified in the report. The work has not been submitted by us for another academic award.')
    para(d,'We understand that the project is a research prototype. Its ICU model uses hospital chart data and does not establish disease detection using a ring. We have not represented its scores as medical diagnoses or clinical advice.')
    for n,u in TEAM:
        leftline(f'{n}  |  USN {u}',11,True,after=2);leftline('Signature: __________________________________________',10,False,after=16)
    d.add_page_break()
    heading(d,'ACKNOWLEDGEMENT',1)
    para(d,'We express our gratitude to BMS College of Engineering for the facilities and academic environment that supported this mini project. We thank the Department of Artificial Intelligence & Data Science for its guidance and encouragement.')
    para(d,'We sincerely thank our project guide, Shruthi K R, Assistant Professor, Department of AI & DS, for her guidance and valuable feedback throughout the project. We also thank Dr. Seemanthini K, Professor and Head of the Department, and the teaching and non-teaching staff for their support.')
    para(d,'We are grateful to our families and friends for their encouragement. We also acknowledge the public dataset contributors and research groups whose work made the project’s exploratory analyses possible; their sources are listed in the references.')
    for n,u in TEAM:centered(f'{n}  |  {u}',11,True,before=5)
    d.add_page_break()
    heading(d,'ABSTRACT',1)
    para(d,'PlumoRing AI is a locally runnable deep-learning mini project that combines an interactive smart-ring design concept with a research workspace for examining wearable and respiratory datasets. The web application presents eight visual ring finishes, an interactive assembly and anatomy views, study summaries, and a text-based research assistant. Its purpose is to make sensing concepts and evidence limitations understandable in a classroom demonstration.')
    para(d,'The project evaluates several public-data tasks separately because they use different sensors, populations and outcomes. The primary disease-related experiment uses one hourly intensive-care chart row to estimate the PhysioNet 2019 SepsisLabel early-warning target. On an internal patient-separated holdout, the baseline achieved ROC-AUC 0.8039 and average precision 0.0689 at 1.16% positive-row prevalence. These uncalibrated retrospective scores are dataset metrics, not patient-level probabilities, diagnoses, alerts or ring outputs. ICU measurements include hospital chart values and are not measurements from the proposed ring.')
    para(d,'Additional feasibility analyses cover COPD exacerbation forecasting, PPG respiratory-rate estimation, apnea/hypopnea event windows and asthma worsening. Results include tasks that did not meet their feasibility gates, which are reported alongside successful metrics. No validated ring-based pulmonary disease model is available in this project. Reliable future evaluation would require ring data collected over time together with reference measurements, confirmed outcomes, ethical oversight and independent participant/site validation.')
    para(d,'Keywords: wearable sensing, smart ring concept, respiratory research, ICU chart data, sepsis early warning, model evaluation, research prototype.',boldlead='Keywords:')
    d.add_page_break()
    heading(d,'TABLE OF CONTENTS',1)
    for line,page_no in [('Abstract','5'),('Executive summary','9'),('1. Background and problem statement','9'),('2. Objectives and scope','10'),('3. Product and interface','10'),('4. System architecture and workflow','13'),('5. Datasets and evidence inventory','14'),('6. Model 1: ICU sepsis early-warning baseline','15'),('7. Other experiments and findings','17'),('8. Chat assistant and language behavior','18'),('9. Privacy, safety and ethics','18'),('10. Project usefulness and demonstration value','18'),('11. Limitations','18'),('12. Future work','19'),('13. Interface and end-to-end workflow','20'),('14. Reproducibility and quality review','20'),('15. Presentation and marketing plan','20'),('16. Conclusion','21'),('References and project records','22')]:
        indexline(line,page_no,10.5)
    d.add_page_break()
    heading(d,'LIST OF FIGURES',1)
    for line,page_no in [('Figure 1.1.1. Aurelia Gold concept render on front sheet','1'),('Figure 3.1.1. Check & chat website screen','11'),('Figure 3.1.2. Ring and anatomy website screen','11'),('Figure 3.1.3. Study data website screen','12'),('Figures 3.6.1–3.6.8. Eight-finish ring design gallery','12–13'),('Figure 6.1.1. Retrospective task metrics chart','15')]:
        indexline(line,page_no)
    d.add_page_break()
    heading(d,'LIST OF TABLES',1)
    for line,page_no in [('Table ES.2.1. Project at a glance','9'),('Table 2.1.1. Objectives and scope','10'),('Table 3.6.1. Eight-finish ring render index','12–13'),('Table 4.1.1. System architecture and workflow','13'),('Table 5.1.1. Datasets and evidence inventory','14'),('Tables 6.1–6.3. Model inputs, results and evaluation metrics','15–17'),('Table 12.1.1. Future work stages','19'),('Table 13.1.1. Interface workflow','20'),('Table 14.1.1. Reproducibility and quality review','20'),('Table 15.1.1. Presentation and marketing plan','21')]:
        indexline(line,page_no)
    d.add_page_break()
    heading(d,'Executive summary')
    para(d,'PlumoRing AI is a student research and design prototype that combines an interactive wearable-ring concept with a web-based respiratory research workspace. It demonstrates how a proposed ring might be explored, how public datasets can be evaluated for relevance, and how model findings can be communicated with their limitations. It is not a clinically validated wearable and does not establish that a ring detects pulmonary disease.')
    para(d,'The current application runs locally at http://127.0.0.1:5000. “Live” in this report means the local application can be launched and interacted with; no evidence in the repository establishes a public production deployment, commercial availability, or clinical service.')
    para(d,'The disease-related model currently wired into Model 1 is a histogram-gradient-boosting baseline trained on PhysioNet/CinC 2019 ICU chart records. It uses one hourly hospital chart row to score the dataset’s SepsisLabel early-warning target. A patient-level internal holdout achieved ROC-AUC 0.804 and average precision 0.0689 at 1.16% positive prevalence. Scores are uncalibrated; this is not a diagnosis, probability, alert, clinical threshold, or ring output.')
    para(d,'Other analyses remain separate by sensor and target. A TOLIFE COPD flare forecast did not beat its no-skill average-precision reference. OSASUD PPG analysis detected annotated apnea/hypopnea windows in a hospital cohort but does not diagnose sleep apnea. BIDMC PPG analysis estimated respiratory rate, not disease. These results are useful feasibility signals and research lessons, not claims about PlumoRing performance.')
    heading(d,'Project at a glance',2)
    table(d,['Area','Current state'],[
      ['Product','Eight ring design finishes, interactive assembly, anatomy illustrations, responsive web experience'],
      ['Model 1','Single hourly ICU chart row to PhysioNet SepsisLabel early-warning target'],
      ['Data relationship','ICU chart data are not ring measurements; no matched ring plus confirmed pulmonary-disease dataset is available here'],
      ['Deployment','Local Flask application, loopback address only; no verified public production deployment'],
      ['Clinical readiness','Research prototype only; not for diagnosis, triage, monitoring or treatment decisions']],[1.55,5.9])
    heading(d,'1. Background and problem statement')
    para(d,'Wearable monitoring could make repeated physiological trends easier to observe, but a plausible form factor does not prove that its sensors can measure a signal reliably or identify a disease. Pulmonary outcomes such as asthma worsening, COPD exacerbations, pneumonia and sleep apnea require different labels, time horizons and reference standards. A model can only be interpreted in the context of its actual sensors, participants, target and validation design.')
    para(d,'The project therefore has two linked but distinct goals: (1) communicate an engaging ring concept, and (2) make the available research evidence understandable without overstating what it proves. This distinction is central to the work.')
    heading(d,'2. Objectives and scope')
    table(d,['Objective','Implemented or evidenced scope'],[
      ['Visualize the proposed device','Interactive ring finishes and assembly controls; illustrative anatomy assets'],
      ['Explain research evidence','Dataset cards and analysis summaries identify population, sensor, target and caveats'],
      ['Demonstrate a disease-related model','One-row ICU chart interface for the PhysioNet SepsisLabel early-warning task'],
      ['Support research questions','Text research assistant can explain project and dataset context; local fallback is limited'],
      ['Prevent overclaiming','UI states that outputs are experimental and not diagnostic; ring/ICU distinction is explicit']],[2.0,5.45])
    heading(d,'3. Product and interface')
    para(d,'The browser interface provides navigation among reading/chat, ring anatomy and study-data areas. The ring page supports selection among eight visual finishes, assembly inspection, rotation, zoom and explode interaction. The anatomy scene is an educational illustration, not patient imaging. A settings and theme system retains the selected finish across pages. The experience is designed to work as a local research presentation without first downloading raw datasets.')
    heading(d,'3.1 Screens from the running website',2)
    para(d,'The following figures are direct browser captures of the local application, included to document the implemented interface rather than substitute marketing artwork. They show the model/chat workflow, interactive ring/anatomy workspace and evidence pages as presented in the prototype.')
    for path,title,note,num in [
      (ART/'website_check_chat.png','Check & chat interface','The screen presents the ICU example workflow and research chat. Model outputs are labelled experimental and are not ring readings or clinical decisions.','3.1.1'),
      (ART/'website_ring_anatomy.png','Ring and anatomy interface','The application’s ring workspace shows selectable concept finishes and interactive anatomy/assembly controls. Visuals illustrate a concept, not verified hardware.','3.1.2'),
      (ART/'website_study_view.png','Study data interface','The study page summarizes public research tasks and their boundaries. Cohorts and metrics are task-specific and should not be ranked as one common benchmark.','3.1.3')]:
        if path.exists():
            d.add_picture(str(path),width=DIn(6.85));d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
            p=para(d,f'Figure {num}. {title}. {note}',align=WD_ALIGN_PARAGRAPH.CENTER)
            for r in p.runs:set_font(r,9,color='555F58',italic=True)
    heading(d,'3.6 Eight-finish ring collection',2)
    para(d,'Figure 3.6. The following eight subfigures are unaltered captures of each finish from the application’s live 3D ring viewer. The parent figure groups the collection; each numbered subfigure documents one visual design and its defining details. All renderings are concepts, not confirmed materials or validated sensing hardware.')
    fig_table=d.add_table(rows=1,cols=2);fig_table.alignment=WD_TABLE_ALIGNMENT.CENTER;fig_table.style='Table Grid';fig_table.autofit=False
    for j,h in enumerate(['Application 3D render','Subfigure and design description']):
        c=fig_table.rows[0].cells[j];c.text='';set_cell_shading(c,'253C35');set_cell_margins(c)
        r=c.paragraphs[0].add_run(h);set_font(r,10,True,'FFFFFF')
    set_repeat_table_header(fig_table.rows[0])
    descriptions=[
      'Champagne-gold rails, jade pinstripe and twelve fine-cut crystal accents. The visual emphasizes a warm polished-metal finish.',
      'Graphite-black body with restrained cool-metal highlights. The dark neutral finish keeps the silhouette understated.',
      'Brushed armor-inspired surface, forest-green channels and the project’s original mask-inspired crest.',
      'Satin-black body with vivid pure-red rails and crisp red indices for the highest-contrast finish in the collection.',
      'Midnight-blue body with icy blue highlights and a cool, luminous edge treatment.',
      'Blush-toned ceramic-inspired body with rose-metal rails and softer, warm detailing.',
      'Sculptural split-band silhouette with rose-gold bridges and a faceted violet/amethyst crest inspired by Athena.',
      'Matte-black body with gold rails and a raised, original bat-inspired badge. The emblem is a project concept, not an official licensed mark.'
    ]
    for i,(theme,imgpath,description) in enumerate(zip(themes,ringpaths,descriptions),1):
        row=fig_table.add_row();trPr=row._tr.get_or_add_trPr();trPr.append(OxmlElement('w:cantSplit'))
        piccell,txtcell=row.cells;set_cell_margins(piccell,70,70,70,70);set_cell_margins(txtcell,90,120,90,120)
        pp=piccell.paragraphs[0];pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.paragraph_format.space_after=DPt(0);pp.add_run().add_picture(str(imgpath),width=DIn(1.78))
        txtcell.text='';p=txtcell.paragraphs[0];p.paragraph_format.space_after=DPt(5);p.paragraph_format.keep_with_next=True
        r=p.add_run(f'Figure 3.6.{i}. {theme[1]}');set_font(r,11,True,theme[4].lstrip('#'))
        p=txtcell.add_paragraph();p.paragraph_format.space_after=DPt(0);p.paragraph_format.line_spacing=1.05
        r=p.add_run(f'{theme[2].capitalize()}. {description}');set_font(r,10,color='202720')
    for row in fig_table.rows:
        row.cells[0].width=DIn(2.02);row.cells[1].width=DIn(4.90)
    report_exhibit(d,'Table','Eight-finish ring render index','Eight application-rendered concept views are paired with concise design descriptions. The captures document appearance only and do not verify materials, manufacturing or sensor performance.')
    heading(d,'4. System architecture and workflow')
    table(d,['Layer','Role'],[
      ['Web interface','HTML/CSS/JavaScript user interface, finish switching, 3D presentation and study explanations'],
      ['Application server','Flask routes and local APIs; serves pages, experiment report and 3D assets'],
      ['Research models','Saved, task-specific pipelines and JSON metrics; experiments kept separate by dataset'],
      ['Research assistant','Text-first explanations; external AI provider depends on local configuration; no key means local fallback'],
      ['Data handling','Demonstration form accepts de-identified research/example chart values; avoid identifiable or live patient data']],[1.5,5.95])
    para(d,'Typical demonstration: launch the server, open the local URL, select a theme, inspect a ring or anatomy scene, open study data to read its source and limitations, then enter a de-identified example row in the ICU experiment. The output refers to the dataset label and input row only. It should not be used to determine a real person’s condition.')
    heading(d,'5. Datasets and evidence inventory')
    table(d,['Dataset','Evidence task','Cohort / result','What it does not establish'],[
      ['PhysioNet/CinC 2019','ICU sepsis early-warning label','40,336 files; about 1.55M hourly rows','No ring measurements; no external hospital validation'],
      ['TOLIFE v2.0','Known-COPD flare forecast, 1–7 days','4,344 eligible participant-days; 80 recorded events','Best AP 0.0169 below prevalence 0.0182; no usable detector'],
      ['HealthRing v2.1','Ring vital-sign estimation','Recovered 29 people; 3,497 windows','No pulmonary diagnosis labels; partial source archive'],
      ['BIDMC','PPG respiration-rate estimation','53 ICU recordings; 832 windows; participant-macro MAE 1.77/min','Vital-sign estimate only, not disease classification'],
      ['OSASUD','Apnea/hypopnea event-window detection','30 participants; 27,627 windows; ROC-AUC 0.780','Hospital stroke-unit event task, not sleep-apnea diagnosis or ring validation'],
      ['AAMOS-00','Past-week asthma medication worsening','18 eligible participants; 224 labeled weeks','Not new asthma diagnosis; sensitivity gate failed'],
      ['COPD PPG release','COPD-versus-control feasibility','Only 6 independent people, 4 COPD / 2 controls','Grouped results unreliable; not verified ring sensor']],[1.15,1.45,2.0,2.75])
    para(d,'These records are not merged into one training table. They differ in population, sensor placement, sampling, outcomes and intended task. A large number of windows does not replace a large number of independent participants.')
    heading(d,'6. Model 1: ICU sepsis early-warning baseline')
    para(d,'Input and target. The model takes one hourly record of named ICU chart fields (vital signs and laboratory values). It predicts the PhysioNet 2019 challenge SepsisLabel early-warning interval, defined in the challenge as up to six hours before recorded sepsis onset. It does not identify the infection source and does not classify asthma, COPD, pneumonia, bronchitis, sleep apnea or other diseases.')
    para(d,'Cohort and split. The baseline used 40,336 patient files and approximately 1.55 million hourly rows. A deterministic patient-level 80/20 split held out 8,073 people for testing (311,230 hourly rows); no person appears in both train and test. This is an internal split of the challenge training data, not independent site or prospective validation.')
    table(d,['Measure','Observed test result','Interpretation'],[
      ['ROC-AUC','0.8039','Ranking metric; does not show calibration or clinical utility'],
      ['Average precision','0.0689','Above 0.01165 positive prevalence on this split; threshold-free metric for imbalanced labels'],
      ['Positive prevalence','1.1647%','Rare label strongly affects precision and interpretation'],
      ['Brier score, uncalibrated','0.01115 vs 0.01151 prevalence reference','Small numerical difference does not validate probabilities; scores are explicitly uncalibrated']],[1.65,1.9,3.8])
    d.add_picture(str(metrics_img),width=DIn(6.9));d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=para(d,'Figure 6.1.1. Retrospective metrics from three different tasks: ICU SepsisLabel early-warning, COPD exacerbation forecasting in people already diagnosed with COPD, and apnea/hypopnea event-window classification. These are not directly comparable because cohorts, labels, windows, prevalence and evaluation designs differ.',align=WD_ALIGN_PARAGRAPH.CENTER)
    for r in p.runs:set_font(r,9,color='555F58',italic=True)
    para(d,'Interpretation guardrail. The interface calls the output an uncalibrated dataset-label score. It is not a person-level probability, diagnostic result, severity score, medical alert or care threshold. A low score cannot rule out sepsis; a high score cannot confirm sepsis. The model does not know whether a reading occurred at rest or during exercise. ICU chart features are hospital measurements, not ring signals.')
    heading(d,'6.1 ICU model input inventory',2)
    para(d,'The interface exposes the model’s 26 challenge fields in grouped sections. These are chart-variable names and units from the ICU data schema, not proposed ring specifications. “Age” and “Gender” are cohort variables; “HospAdmTime” and “ICULOS” encode timing. The interface validates plausible entry limits but does not determine that a value is normal for a particular patient.')
    table(d,['Input group','Fields used','What the group represents'],[
      ['Vital signs','HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2','Recorded heart rate, oxygen saturation, temperature, blood pressure, breathing rate and end-tidal carbon dioxide'],
      ['Blood gas and chemistry','BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2','Blood gas / acid-base measurements and inspired oxygen fraction'],
      ['Laboratory values','BUN, Creatinine, Glucose, Lactate, Potassium, Hgb, WBC, Platelets','Renal, metabolic, blood count and chemistry chart values'],
      ['Cohort and time','Age, Gender, HospAdmTime, ICULOS','Demographic fields and elapsed hospital/ICU timing fields']],[1.3,2.0,3.62])
    heading(d,'6.2 Row preparation and missing data',2)
    para(d,'For each submitted example, the inference path creates a single-row record in the saved model’s required feature order. Fields left blank become missing values and are handled with medians learned from training data. The interface reports entered-field count and the number imputed. This strategy makes the experiment runnable with partial rows, but a heavily incomplete row can be poorly represented and should not be treated as equivalent to a complete chart record.')
    para(d,'A minimum input gate requires at least one vital-sign field. The server validates field names, finite numeric values and feature bounds before running inference. Unrecognized fields and invalid values are rejected; the browser does not silently reinterpret ICU measurements as ring data. No direct patient identifier is part of the feature list.')
    heading(d,'6.3 Evaluation metrics in plain language',2)
    table(d,['Metric','Plain-language meaning','Limit in this project'],[
      ['ROC-AUC','How often a randomly selected positive row is ranked above a negative row across thresholds','Does not select a safe clinical threshold or show calibrated probability'],
      ['Average precision','Precision/recall summary that is informative when positive labels are rare','Depends strongly on prevalence; 0.0689 is not 6.89% patient risk'],
      ['Brier score','Average squared error of probability-like model outputs','The output is uncalibrated; the small difference from prevalence baseline is not clinical validation'],
      ['Positive prevalence','Share of held-out rows marked positive','At 1.16%, many high-looking rankings can still have low precision']],[1.15,2.75,3.02])
    para(d,'The challenge dataset is hourly and labels a temporal early-warning interval. Evaluation by row is not equivalent to evaluating one independent decision per patient: one person may contribute many rows. Grouping the train/test split by patient prevents direct person overlap, but a future study must also define a clinically meaningful decision time, lead time, alarm burden and patient-level utility analysis.')
    heading(d,'7. Other experiments and findings')
    heading(d,'7.1 COPD exacerbation feasibility',2)
    para(d,'TOLIFE v2.0 analysis used a seven-day lookback to forecast clinically recorded moderate/severe COPD exacerbation one to seven days after an observation day, among people already diagnosed with COPD. Five-fold participant-grouped validation used 4,344 eligible days from 68 participants, 79 positive forecast days and 80 recorded exacerbation events. The random forest had ROC-AUC 0.487 and average precision 0.0169; the no-skill prevalence reference was 0.0182. Since average precision did not beat that reference, the project does not enable a patient-facing flare result.')
    heading(d,'7.2 Ring signal estimation',2)
    para(d,'HealthRing v2.1 includes real ring PPG and motion with reference vital signs but no pulmonary diagnosis labels. A source archive was structurally incomplete. Local repair recovered 29 participants and 3,497 windows. Participant-held-out respiratory-rate estimation produced ring-specific errors, but this small partial subset cannot support disease classification or general ring performance claims.')
    heading(d,'7.3 PPG respiratory-rate benchmark',2)
    para(d,'BIDMC analysis used only pulse-oximeter PPG as input and manual breath annotations as targets: 832 thirty-second windows across 53 ICU recordings. Nested participant-held-out selection achieved participant-macro mean absolute error of 1.77 breaths/min. This supports a narrow signal-estimation experiment. It does not diagnose lung disease, and the data come from ICU patients rather than free-living ring wear.')
    heading(d,'7.4 Apnea/hypopnea event windows',2)
    para(d,'OSASUD contains physician-annotated 30-second apnea/hypopnea windows from overnight monitoring in hospitalized stroke-unit patients. The strict PPG-only candidate reached participant-weighted ROC-AUC 0.780 and average precision 0.633 against 0.313 prevalence. Model selection and scoring on the same grouped comparison can make the selected result optimistic. The task is event-window classification, not an obstructive sleep apnea diagnosis and not ring validation.')
    heading(d,'7.5 Asthma worsening',2)
    para(d,'AAMOS-00 provides weekly reports and MiBand3 heart-rate/activity summaries in an asthma cohort. The project target is past-week systemic corticosteroid use above usual, not asthma diagnosis or future attack prediction. Only 18 participants met the analysis criteria and six contributed positive weeks; sensitivity was 0.298 at the stated operating point, so the predeclared sensitivity gate failed.')
    heading(d,'8. Chat assistant and language behavior')
    para(d,'The chat feature is intended to explain study context and general educational information. It may attach currently entered ICU fields when the interface conditions are met, but that only supplies context; it does not make the assistant a clinician or improve a validated patient-level prediction. Without a configured provider key, the local reference mode has limited responses and may respond in English even when a different language is selected. The interface is text-only in this project version; microphone and spoken output are not part of the demonstration.')
    heading(d,'9. Privacy, safety and ethics')
    bullets_text=['Use de-identified research/example values only; do not enter identifiable or live patient data.','Present scores as experimental dataset outputs, not diagnosis or care advice.','Do not claim ring measurement equivalence based on ICU, wrist, mattress, finger-clip or PSG sensors.','Use participant-separated validation and report prevalence, uncertainty, exclusions and missingness.','Any prospective human study requires institutional ethics review, informed consent, secure storage and appropriate governance.','Future medical claims require clinical validation and regulatory assessment appropriate to intended use.']
    for b in bullets_text:para(d,'- '+b)
    heading(d,'10. Project usefulness and demonstration value')
    para(d,'As an educational prototype, PlumoRing AI makes the gap between product design and clinical evidence visible. A teacher or reviewer can inspect the concept, explore a 3D assembly, compare actual datasets, see both positive and negative research findings, and discuss why data collected from a ring over time would be needed. The current value is in interface design, transparent evidence synthesis and research planning—not in individual patient diagnosis.')
    heading(d,'11. Limitations')
    for b in ['No validated PlumoRing ring-based pulmonary disease model exists in the repository.','The sepsis model relies on hospital labs and chart values and uses an internal challenge-data split.','Retrospective public datasets may have selection bias, missingness, clinical workflow artifacts and limited representation.','Rare positives make precision-sensitive metrics unstable and limit practical interpretation.','Some exploratory evaluations are small or selected on the same grouped folds; their results may be optimistic.','The ring render, 3D anatomy and feature descriptions are concepts; hardware tolerances and sensor performance have not been established.','Local app availability does not mean the product is publicly hosted, secure for clinical use, or commercially launched.']:
        para(d,'- '+b)
    heading(d,'12. Future work')
    table(d,['Stage','Work needed','Evidence gate'],[
      ['1. Hardware feasibility','Measure PPG, motion, temperature, skin contact, fit and battery under controlled conditions','Repeatable signal quality against reference instruments'],
      ['2. Wearability pilot','Study comfort, adherence and missingness across diverse users and activities','Acceptable usability and data coverage'],
      ['3. Longitudinal cohort','Collect ring streams with reference measurements and confirmed outcomes over weeks/months','Ethically approved, governed, linked participant-level dataset'],
      ['4. Model development','Pre-register targets; split by participant and site; compare to no-skill and clinical baselines','External test, calibration, subgroup and uncertainty analysis'],
      ['5. Translation','Evaluate safety, privacy, accessibility, regulatory and manufacturing requirements','Independent review before any intended clinical use']],[1.3,3.35,2.8])
    heading(d,'13. Interface and end-to-end workflow')
    para(d,'The main shell separates three destinations. Check & chat presents the ICU chart experiment and text research assistant. Ring & anatomy contains the product concept, interactive assembly, component explanations and educational heart/lung scene. Study data contains dataset cards and methods. A shared theme selector changes the overall interface and ring finish; the selected design persists locally. The desktop navigation can collapse into an icon rail, while narrow-screen layouts use a bottom navigation bar.')
    table(d,['User action','System response','User-facing explanation'],[
      ['Choose a theme','Applies one of eight color/material identities across the interface and 3D ring','Personalization changes appearance only'],
      ['Select a ring part','Updates part description and isolated representative geometry','Component geometry is illustrative pending final CAD'],
      ['Change animation / rotate','Updates the viewer controls and ring presentation','Motion is visual; no sensor stream is connected'],
      ['Enter ICU example row','Validates named fields, applies trained preprocessing and returns raw label score','Output relates only to the ICU dataset label'],
      ['Ask a research question','Sends text plus eligible context when configured; otherwise local fallback','Assistant explains context and cannot diagnose']],[1.4,2.65,2.87])
    para(d,'The experience is served from a loopback address at http://127.0.0.1:5000. That is a locally runnable prototype. Public hosting, uptime, deployment security, user accounts, remote data retention and commercial operations have not been established by the repository.')
    heading(d,'14. Reproducibility and quality review')
    para(d,'Model metrics are stored as machine-readable JSON beside the analysis code. The sepsis baseline can be reproduced with the documented training script when the challenge training data are available locally. The data archives are excluded from version control; the interface can still be presented without downloading them because it serves the aggregate evaluation records and saved baseline artifact.')
    table(d,['Quality dimension','Current project evidence','Next validation step'],[
      ['Data provenance','Named public datasets and local study-plan records','Retain source versions, license terms, checksum and retrieval date'],
      ['Split integrity','Patient-separated holdout for ICU baseline; grouped participants in other analyses','Independent site and prospective cohort; lock final test set'],
      ['Reproducibility','Saved metric JSON, analysis scripts and model artifact','Pin environment and data versions; rerun cleanly on another machine'],
      ['Interface behavior','Manual/browser checks for navigation, theme persistence, 3D controls and form response','Automated regression suite, accessibility audit and device matrix'],
      ['Clinical performance','No clinically validated endpoint or operating threshold','Pre-register outcomes, calibrate and evaluate patient-level utility']],[1.35,2.8,2.77])
    para(d,'The numbers in this report are reproducibility claims about recorded analyses, not prospective claims about how the product will perform. Where an evaluation is small, partial, selected on the same folds, or below its no-skill reference, that limitation is stated alongside the result.')
    heading(d,'15. Presentation and marketing plan')
    para(d,'The most accurate audience for the current concept is educational and research-oriented: students, instructors, wearable-design teams and investigators assessing sensing ideas. Communication should lead with the interactive design and then explain the difference between the proposed ring and the available datasets. The project has not yet tested market demand or established a sales channel, price, manufacturing cost or launch date.')
    table(d,['Marketing asset','Purpose','Evidence-safe execution'],[
      ['Eight-design 3D collection','Make the design concept memorable','Show all eight app-rendered themes; label them concept finishes'],
      ['Short assembly walkthrough','Demonstrate interactivity and design details','Capture rotation and component inspection; do not imply measurements are live'],
      ['Research explainer','Make dataset methods understandable','Name the cohort, sensor, target, result and limitation together'],
      ['Classroom demonstration','Invite questions and design feedback','Use de-identified examples and explain that the score is not a diagnosis'],
      ['User interviews','Test comprehension and visual appeal','Measure understanding, task success and accessibility; do not infer health benefit']],[1.55,2.35,3.02])
    para(d,'Suggested core message: “PlumoRing AI is an interactive wearable concept and research workspace that helps people explore sensing ideas and examine the evidence behind them.” Avoid statements such as “detects sepsis,” “predicts lung disease from your ring,” or “medical-grade,” which are not supported by current evidence.')
    heading(d,'16. Conclusion')
    para(d,'PlumoRing AI is a working local research prototype with eight distinctive ring design themes, interactive product and anatomy views, a dataset exploration workflow, a text research assistant and multiple documented public-data experiments. Its strongest disease-related model currently scores a sepsis early-warning dataset label from ICU chart data; it does not diagnose sepsis and is not based on ring signals. Other experiments reveal useful signal-estimation opportunities and important failures. The next meaningful step is not to broaden disease claims, but to gather reliable ring measurements paired with clinical reference outcomes and validate them rigorously across new participants and sites.')
    d.add_page_break();heading(d,'References and project records')
    for label,url in [
      ('PhysioNet. Computing in Cardiology Challenge 2019: Sepsis dataset.','https://physionet.org/content/challenge-2019/1.0.0/'),
      ('TOLIFE Clinical Study A Health Indices v2.0.','https://doi.org/10.5281/zenodo.23263785'),
      ('OSASUD dataset, overnight polysomnography and PPG.','https://doi.org/10.1038/s41597-022-01272-y'),
      ('BIDMC PPG and Respiration Dataset 1.0.0.','https://physionet.org/content/bidmc/1.0.0/')]:
        p=d.add_paragraph(style='List Number');p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.line_spacing=1.1;p.paragraph_format.space_after=DPt(6);hyperlink(p,label,url)
    p=d.add_paragraph(style='List Number');p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.line_spacing=1.1;p.paragraph_format.space_after=DPt(6);hyperlink(p,'PlumoRing AI project repository and source code.','https://github.com/bhuvanteja-0722/PlumoRingAi')
    for rtext in [
      'Project analysis records: models/physionet_sepsis_icu_baseline_metrics.json; models/pulmonary_feasibility_metrics.json; models/osasud_ppg_event_metrics.json; models/aamos_asthma_worsening_metrics.json; models/bidmc_ppg_respiratory_rate_metrics.json; models/healthring_ring_vitals_metrics.json.',
      'Project context: README.md, DATASET_PLAN.md and MODEL_INTEGRATION.md in the PlumoRingAi repository.']:
        p=para(d,rtext,style='List Number');p.alignment=WD_ALIGN_PARAGRAPH.LEFT
    # Font and alignment consistency, including tables and footers.
    for p in d.paragraphs:
        if p.style.name not in ('Title','Heading 1','Heading 2') and p.alignment is None:p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        for r in p.runs:
            if r.font.name!='Times New Roman':set_font(r,12)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=footer.add_run('PlumoRing AI  |  Project Report  |  ');set_font(r,9,color='68736D');add_page_field(footer)
    d.save(OUT/'PlumoRingAI_Project_Report.docx')

save_project_deck();save_marketing_deck();save_report()
print('Created',*[p.name for p in OUT.glob('*') if p.is_file()],sep='\n')
