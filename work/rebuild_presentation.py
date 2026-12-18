from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'deliverables'; A=OUT/'assets'
R=Presentation();R.slide_width=Inches(13.333);R.slide_height=Inches(7.5)
BG='0D1415'; PANEL='172324'; PANEL2='1B2C2D'; LINE='344849'; WHITE='F5F4EE'; MUTED='B7C3BF'; TEAL='7BD2BE'; GOLD='D8B76E'; RED='F27273'; BLUE='8CC8E8'

def rgb(x):return RGBColor.from_string(x)
def rect(s,x,y,w,h,fill=PANEL,line=LINE,round=True):
 sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if round else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill);sh.line.color.rgb=rgb(line);sh.line.width=Pt(.8);return sh
def txt(s,t,x,y,w,h,size=16,color=WHITE,bold=False,font='Aptos',align=PP_ALIGN.LEFT,margin=.04):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=Inches(margin);tf.margin_top=tf.margin_bottom=Inches(margin);tf.vertical_anchor=MSO_ANCHOR.MIDDLE
 for i,line in enumerate(t.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.alignment=align;p.space_after=Pt(2)
  for r in p.runs:r.font.name=font;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(color)
 return sh
def base(tag,title,sub=''):
 s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(BG)
 txt(s,tag.upper(),.55,.18,11,.25,9,TEAL,True)
 txt(s,title,.55,.48,12.1,.58,26,WHITE,True)
 if sub:txt(s,sub,.58,1.08,12,.4,11,MUTED)
 # narrow accent and footer matching BMSCE academic template rhythm
 sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(.55),Inches(7.08),Inches(12.2),Inches(.012));sh.fill.solid();sh.fill.fore_color.rgb=rgb(LINE);sh.line.fill.background()
 txt(s,'BMS COLLEGE OF ENGINEERING  /  DEPARTMENT OF AI & DS',.58,7.12,9,.2,7,MUTED,True)
 txt(s,'18 DEC 2026',9.8,7.12,1.6,.2,7,MUTED,align=PP_ALIGN.RIGHT)
 txt(s,f'{len(R.slides):02}',12.05,7.1,.65,.22,9,TEAL,True,align=PP_ALIGN.RIGHT)
 return s
def bullet_list(s,items,x=.85,y=1.7,w=11.5,size=17,gap=.68):
 for i,item in enumerate(items):
  yy=y+i*gap;txt(s,f'{i+1:02}',x,yy,.42,.35,10,TEAL,True);txt(s,item,x+.58,yy,w-.58,gap-.08,size,WHITE)
def card(s,x,y,w,h,title,body,accent=TEAL,ts=15,bs=12):
 rect(s,x,y,w,h);txt(s,title,x+.18,y+.12,w-.36,.34,ts,accent,True);txt(s,body,x+.18,y+.56,w-.36,h-.66,bs,MUTED)
def img(s,path,x,y,w,h):
 p=Path(path)
 if p.exists():
  im=Image.open(p); iw,ih=im.size; ratio=min(w/iw,h/ih);ww,hh=iw*ratio,ih*ratio;s.shapes.add_picture(str(p),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
def add_theme(s,i,x,y,w,h):
 names=['AURELIA GOLD','ONYX','DOOMSDAY','RED / BLACK','ARCTIC','ROSE','ATHENA','BATMAN / DARK KNIGHT'];files=['gold','onyx','doomsday','red','arctic','rose','athena','batman'];colors=[GOLD,'B7C3BF','83B393,','F27273',BLUE,'E8AABC','C990E8','F1C846'];
 rect(s,x,y,w,h,'111B1C',LINE);img(s,A/f'ring_{files[i]}.png',x+.08,y+.04,w-.16,h*.64);txt(s,names[i],x+.16,y+h*.69,w-.3,.26,10,colors[i].rstrip(','),True);txt(s,['Gold / jade · bezel-set crystals','Graphite / cool-metal','Armor / emerald crest','Satin black / pure red','Midnight / ice blue','Blush / rose metal','Amethyst / rose-gold crest','Black / gold emblem'][i],x+.16,y+h*.80,w-.28,.32,8,MUTED)
# 1 title
s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(BG)
# institution mark and layered color fields
rect(s,.72,.36,.62,.62,'FFFFFF','FFFFFF',False);img(s,A/'bmsce_seal.png',.76,.40,.54,.54)
rect(s,8.2,.35,4.55,6.45,'132222','132222');
for yy,fn,label,accent in [(.66,'ring_athena.png','ATHENA  /  AMETHYST','C990E8'),(2.74,'ring_gold.png','AURELIA  /  GOLD',GOLD),(4.82,'ring_batman.png','DARK KNIGHT  /  BLACK & GOLD','F1C846')]:
 rect(s,8.42,yy,4.12,1.72,'101A1A','263838')
 img(s,A/fn,8.56,yy+.08,3.84,1.28)
 txt(s,label,8.66,yy+1.39,3.65,.22,8,accent,True,align=PP_ALIGN.CENTER)
txt(s,'BMS COLLEGE OF ENGINEERING  /  AI & DS',1.5,.48,6.3,.28,10,TEAL,True)
txt(s,'PLUMORING\nAI',.72,1.05,6.8,1.35,36,WHITE,True)
txt(s,'A ring concept.\nA research workspace.\nA clear line between them.',.72,2.55,7.0,1.4,25,WHITE,True)
txt(s,'Deep Learning Mini Project Presentation',.78,4.1,6.8,.38,15,MUTED)
txt(s,'Guided by  Shruthi K R  ·  Assistant Professor',.78,4.72,6.8,.32,11,GOLD,True)
txt(s,'Bhuvan Teja Ponakala  ·  1BM24AD039\nNM Vijeyendranath  ·  1BM24AD028\nBavisetti Maheswar  ·  1BM24AD011',.78,5.14,6.9,1.0,11,WHITE)
txt(s,'Research prototype  /  No validated ring disease detection',.78,6.56,7.0,.28,9,MUTED)
#2 agenda
s=base('00 / AGENDA','A clear path through the project','Concept → evidence → implementation → results → next steps')
agenda=['Overview / background','Motivation','Key challenges','Problem statement','System requirements','Expected outcomes / contributions','Gantt chart','Proposed system','Detailed design','Implementation','Experimental results','Conclusion','References']
for i,a in enumerate(agenda):
 col=i//7;row=i%7;x=.85+col*6.1;y=1.65+row*.69
 txt(s,f'{i+1:02}',x,y,.48,.38,12,TEAL,True);txt(s,a,x+.62,y,5.1,.4,16,WHITE,True)
#3 overview
s=base('01 / OVERVIEW & BACKGROUND','A wearable concept paired with an evidence workspace','One interface makes the design tangible and the limits of current evidence visible.')
card(s,.7,1.75,3.8,1.65,'01  EXPLORE','Eight ring identities, switchable across the site.',GOLD)
card(s,4.75,1.75,3.8,1.65,'02  INSPECT','Interactive assembly and educational anatomy views.',TEAL)
card(s,8.8,1.75,3.8,1.65,'03  LEARN','Dataset cards explain cohort, sensor, outcome and limits.',BLUE)
bullet_list(s,['Objective: demonstrate an interactive wearable design concept.','Objective: compare public datasets for sensor and disease-outcome fit.','Objective: present retrospective model results with clear boundaries.','The application runs locally; it is not a deployed medical service.'],x=.95,y=4.15,w=11.4,size=14,gap=.55)
#4 Motivation
s=base('02 / MOTIVATION','A credible wearable story starts with the data gap','Current public data answer useful questions—but rarely the ring disease question directly.')
card(s,.72,1.72,3.8,1.45,'01  PLACEMENT','Finger ring, wrist wearable, ICU chart and PSG sensors are not interchangeable.',TEAL,14,11)
card(s,4.76,1.72,3.8,1.45,'02  OUTCOMES','Vital-sign estimation, event windows and clinician-recorded disease labels differ.',GOLD,14,11)
card(s,8.8,1.72,3.8,1.45,'03  OPPORTUNITY','Show what can be explored today and what paired ring studies must add.',BLUE,14,11)
img(s,A/'task_metrics.png',1.0,3.5,7.8,2.6);rect(s,9.15,3.62,3.05,2.15,'1A2525');txt(s,'The motivation',9.42,3.83,2.5,.35,15,TEAL,True);txt(s,'Make wearable research easier to understand without turning unlike datasets into one disease claim.',9.42,4.3,2.45,1.2,14,WHITE)
#5 challenges
s=base('03 / KEY CHALLENGES','Five gaps shape the engineering work','Each challenge changes what the prototype can responsibly show.')
bullet_list(s,['No paired ring-stream dataset with confirmed pulmonary outcomes.','ICU data include laboratory and bedside chart fields absent from a consumer ring.','Rare outcomes make positive predictions hard to interpret.','Small exploratory cohorts and incomplete archives limit generalization.','An attractive 3D concept does not prove fit, sensor quality or clinical utility.'],x=.9,y=1.7,w=11.5,size=16,gap=.86)
#6 divider
s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb('122629');img(s,A/'ring_red.png',7.0,1.2,5.7,4.9);txt(s,'04  /  PROBLEM STATEMENT',.85,.68,7,.35,11,TEAL,True);txt(s,'How can we make a\nwearable concept\nresearchable?',.85,1.6,7.2,2.7,34,WHITE,True);txt(s,'The evidence gap is part of the design problem.',.9,5.35,6.2,.55,17,GOLD,True);txt(s,'05',12.05,7.1,.65,.22,9,TEAL,True,align=PP_ALIGN.RIGHT)
#7 3-line problem
s=base('04 / PROBLEM STATEMENT','The problem in one statement','')
rect(s,.85,1.85,11.65,3.55,'142122','37504D')
txt(s,'There is no reliable ring-based pulmonary dataset in this project that pairs long-duration ring signals with reference measurements and confirmed disease outcomes. ICU records let us explore a bounded disease-related label, but they do not establish what the proposed ring can measure or detect.',1.25,2.25,10.85,2.7,23,WHITE,True)
txt(s,'Research question: how can a transparent prototype connect wearable design, available evidence and the data required for valid future testing?',1.15,5.82,11.0,.6,14,TEAL,True)
#8 requirements tech
s=base('05 / SYSTEM REQUIREMENTS','What the current prototype uses','Local research demonstration; actual sensor hardware is not connected.')
card(s,.72,1.72,5.75,1.65,'HARDWARE','Developer computer and a modern browser. No ring or patient sensor is required for the demo.',GOLD,15,12)
card(s,6.82,1.72,5.75,1.65,'SOFTWARE','Python / Flask server; HTML, CSS and JavaScript front end; Three.js/WebGL for interactive 3D.',TEAL,15,12)
card(s,.72,3.75,5.75,1.65,'LANGUAGES','Python for routes and model inference; JavaScript for page behavior and visualization; HTML/CSS for layout.',BLUE,15,12)
card(s,6.82,3.75,5.75,1.65,'TOOLS & DATA','Saved model artifacts, JSON metric records, public research datasets and browser-based checks.',GOLD,15,12)
#9 responsible req
s=base('05 / SYSTEM REQUIREMENTS','Ethics, compute and environmental considerations','Report what was measured; do not invent a training cost or power figure.')
bullet_list(s,['Ethics: use de-identified research/example values only; prospective human studies require review and consent.','Responsible AI: label model scores as uncalibrated research outputs; no diagnosis or care threshold.','Training and testing: retrospective artifacts run locally; compute cost was not separately measured.','Power: no wearable power draw is measured because prototype ring hardware is not connected.','Environment: no lifecycle or manufacturing assessment has been completed.'],x=.9,y=1.68,w=11.5,size=15,gap=.88)
#10 expected outcomes
s=base('06 / EXPECTED OUTCOME','Useful outputs for a classroom and research discussion','')
for i,(h,b) in enumerate([('A visible concept','Eight original app-rendered ring designs and an interactive assembly.'),('An explainable workflow','Screens make model inputs, result context and study limits inspectable.'),('A bounded experiment','An ICU SepsisLabel baseline demonstrates retrospective modeling, not ring sensing.'),('A next-study plan','Specific requirements for paired ring streams, references and confirmed outcomes.')]):
 x=.78+(i%2)*6.15;y=1.75+(i//2)*2.15;card(s,x,y,5.72,1.68,h,b,[GOLD,TEAL,BLUE,'E8AABC'][i],16,13)
#11 gantt
s=base('07 / PROJECT GANTT','Work sequence and status','Stage-based schedule: exact calendar durations were not recorded in the project log.')
phases=['Scope & interface','Ring designs / 3D','Dataset review','Model experiments','Website integration','Evaluation & report','Prospective ring study']
status=[6,6,6,6,6,6,1]
for i,lab in enumerate(phases):
 y=1.63+i*.67;txt(s,lab,.85,y,2.25,.35,12,WHITE,i==6)
 for j in range(6):
  x=3.25+j*1.15;rect(s,x,y+.02,1.0,.27,'223030','344849',False)
  if j<status[i]:
   fill=TEAL if i<6 else GOLD;rr=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y+.02),Inches(1.0),Inches(.27));rr.fill.solid();rr.fill.fore_color.rgb=rgb(fill);rr.line.fill.background()
 txt(s,'DONE' if i<6 else 'NEXT STUDY',10.45,y,1.8,.3,9,TEAL if i<6 else GOLD,True)
for j,l in enumerate(['S1','S2','S3','S4','S5','S6']):txt(s,l,3.25+j*1.15,1.33,1,.22,8,MUTED,True,align=PP_ALIGN.CENTER)
#12 proposed system block diagram
s=base('08 / PROPOSED SYSTEM','A modular research workflow','Inputs are clearly separated by origin; the output remains an experimental dataset score.')
items=[('INPUTS','De-identified ICU chart row\nPublic dataset records\nWebsite interaction'),('PREPARE','Validate fields\nReport missing values\nTraining-set median fill'),('ANALYZE','Saved HGB baseline\nTask-specific evaluations\nGrouped / patient splits'),('PRESENT','Raw label score\nStudy evidence cards\nLimitations & next steps')]
for i,(h,b) in enumerate(items):
 x=.62+i*3.18;rect(s,x,2.2,2.72,2.2,'172627','3A5755');txt(s,f'{i+1:02}  {h}',x+.2,2.48,2.3,.38,13,[GOLD,TEAL,BLUE,'E8AABC'][i],True);txt(s,b,x+.2,3.05,2.3,1.1,13,WHITE)
 if i<3:txt(s,'→',x+2.78,2.95,.36,.5,24,TEAL,True,align=PP_ALIGN.CENTER)
txt(s,'NO RING STREAM IS CONNECTED  /  ICU CHART VALUES ARE NOT RING MEASUREMENTS',1.0,5.12,11.2,.4,11,GOLD,True,align=PP_ALIGN.CENTER)
#13 design UI
s=base('09 / DETAILED DESIGN 01','A three-part interface, one shared theme system','Module: browser experience  |  Input: user selections and navigation  |  Output: themed pages and interactive views')
for i,(file,title) in enumerate([('website_check_chat.png','CHECK & CHAT'),('website_ring_anatomy.png','RING & ANATOMY'),('website_study_view.png','STUDY DATA')]):
 x=.72+i*4.2;rect(s,x,1.8,3.82,3.48,'111A1A',LINE);img(s,A/file,x+.1,1.92,3.62,2.7);txt(s,title,x+.15,4.75,3.5,.28,11,TEAL,True)
txt(s,'Theme selection persists across pages. The desktop sidebar collapses, and narrow screens use responsive navigation.',.92,5.72,11.5,.62,14,WHITE)
#14 detailed evidence module
s=base('09 / DETAILED DESIGN 02','Evidence cards keep unlike studies distinct','Module: dataset review  |  Input: public study records  |  Output: task, cohort, sensor, metric and boundary')
img(s,A/'task_metrics.png',.72,1.72,8.5,3.8);card(s,9.45,1.95,3.0,1.35,'COMPARE CAREFULLY','Each bar belongs to a different target and cohort.',GOLD,13,11);card(s,9.45,3.62,3.0,1.35,'KEEP LIMITS VISIBLE','A metric is not a ring result or clinical claim.',TEAL,13,11)
txt(s,'Method: report prevalence and split design beside metrics; retain negative findings where the candidate does not beat its reference.',.95,5.9,11.5,.6,13,WHITE)
#15 detailed ICU model
s=base('09 / DETAILED DESIGN 03','Model 1: an ICU early-warning label experiment','Input: one hourly chart row  |  Output: uncalibrated score for the PhysioNet SepsisLabel early-warning target')
card(s,.72,1.75,3.65,1.55,'26 CHART FIELDS','Vital signs, labs, demographic and timing variables; blank values are imputed.',GOLD,14,11)
card(s,4.84,1.75,3.65,1.55,'PATIENT HOLDOUT','80/20 split grouped by person: 32,263 train and 8,073 held-out people.',TEAL,14,11)
card(s,8.96,1.75,3.65,1.55,'HELD-OUT RESULTS','ROC-AUC 0.8039; AP 0.0689 at 1.1647% positive-row prevalence.',BLUE,14,11)
img(s,A/'website_check_chat.png',.9,3.55,5.6,2.65);txt(s,'The UI shows the input form, missing-field count and score context. It does not identify infection source or make a patient diagnosis.',6.85,3.92,5.15,1.55,17,WHITE,True)
#16 implementation
s=base('10 / IMPLEMENTATION','The algorithm and its assumptions','')
for i,(h,b) in enumerate([('1  Validate','Accept recognized chart features and finite numeric values; reject invalid input.'),('2  Prepare','Preserve saved feature order; median-impute missing values from training data.'),('3  Infer','Run the stored histogram gradient-boosting classifier on one row.'),('4  Explain','Show raw uncalibrated score, dataset target, missingness and limits.')]):
 y=1.62+i*1.02;rect(s,.85,y,11.55,.78,'162323','344849');txt(s,h,1.1,y+.12,2.0,.46,14,TEAL,True);txt(s,b,3.2,y+.12,8.8,.48,13,WHITE)
txt(s,'Assumption / limit: model training used ICU chart data; this implementation does not validate consumer-ring sensors or pulmonary disease detection.',1.05,6.0,11.2,.55,13,GOLD,True)
#17 results table
s=base('11 / EXPERIMENTAL RESULTS 01','Results by research question','Different cohorts, sensors and targets; do not compare these as one benchmark leaderboard.')
rows=[('ICU SepsisLabel','1.55M hourly rows / 40,336 files','ROC-AUC .8039; AP .0689','Internal patient split; uncalibrated'),('COPD flare','4,344 days / 68 participants','AP .0169 vs .0182 prevalence','No-skill reference not beaten'),('BIDMC breathing rate','832 windows / 53 ICU recordings','MAE 1.77 breaths/min','Vital-sign estimate only'),('OSASUD event windows','27,627 windows / 30 people','ROC-AUC .780; AP .633','Hospital event-window task'),('AAMOS asthma worsening','18 people / 224 weeks','Sensitivity .298','Predeclared gate failed')]
headers=['TASK','DATA','RESULT','INTERPRETATION']; widths=[2.2,2.65,2.45,3.7]; x0=.7; y0=1.72
for j,h in enumerate(headers):rect(s,x0+sum(widths[:j]),y0,widths[j],.5,'24403D','24403D',False);txt(s,h,x0+sum(widths[:j])+.1,y0+.06,widths[j]-.2,.32,9,TEAL,True)
for i,row in enumerate(rows):
 y=y0+.55+i*.82
 for j,v in enumerate(row):
  rect(s,x0+sum(widths[:j]),y,widths[j],.72,'162323' if i%2==0 else '1A2929',LINE,False);txt(s,v,x0+sum(widths[:j])+.11,y+.08,widths[j]-.22,.54,10,WHITE if j<3 else MUTED,j==0)
txt(s,'No ring-based pulmonary disease model passed clinical validation: no matched ring stream and confirmed disease outcome are available.',.95,6.62,11.3,.32,11,GOLD,True)
#18 website output flow
s=base('11 / EXPERIMENTAL RESULTS 02','The website connects the story, step by step','Browser snapshots from the local application: explore → inspect → review evidence.')
for i,(file,title,desc) in enumerate([('website_check_chat.png','01  CHECK & CHAT','ICU form and text research assistant.'),('website_ring_anatomy.png','02  RING & ANATOMY','Theme switch, 3D ring and anatomy exploration.'),('website_study_view.png','03  STUDY DATA','Study methods, metrics and limitations.')]):
 x=.63+i*4.23;rect(s,x,1.75,3.86,3.75,'101A1A',LINE);img(s,A/file,x+.1,1.88,3.66,2.85);txt(s,title,x+.18,4.82,3.5,.25,10,TEAL,True);txt(s,desc,x+.18,5.12,3.47,.38,9,MUTED)
txt(s,'Local prototype: 127.0.0.1:5000  /  Screens show the browser UI; no live patient data or ring stream.',.92,6.05,11.5,.38,12,WHITE)
#19 conclusion
s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb('142321');img(s,A/'ring_gold.png',7.15,1.05,5.5,4.8);txt(s,'12 / CONCLUSION',.82,.62,6,.3,10,TEAL,True);txt(s,'A polished concept.\nA bounded experiment.\nA clear next study.',.82,1.38,7.6,2.6,30,WHITE,True);txt(s,'The ICU model demonstrates retrospective label scoring from hospital records. It does not show that this ring detects disease.',.9,4.55,6.0,1.08,16,MUTED);txt(s,'NEXT  /  Pair long-wear ring data with reference measures and confirmed outcomes.',.9,6.14,11,.45,12,GOLD,True);txt(s,'19',12.05,7.1,.65,.22,9,TEAL,True,align=PP_ALIGN.RIGHT)
#20 references 1
s=base('13 / REFERENCES 01','Datasets and evaluation sources','Reference style follows the department template; live links are included for verification.')
refs=['[1] Reyna, M. A., et al. “Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.” Computing in Cardiology, 2019. PhysioNet: https://physionet.org/content/challenge-2019/1.0.0/','[2] TOLIFE. Clinical Study A Health Indices v2.0, Zenodo. https://doi.org/10.5281/zenodo.23263785','[3] OSASUD dataset, overnight polysomnography and PPG. Scientific Data. https://doi.org/10.1038/s41597-022-01272-y','[4] Pimentel, M. A. F., et al. BIDMC PPG and Respiration Dataset, version 1.0.0. PhysioNet. https://physionet.org/content/bidmc/1.0.0/','[5] AAMOS-00 asthma cohort and HealthRing v2.1 records: see project DATASET_PLAN.md and models/ metrics JSON for source records and analysis details.']
for i,t in enumerate(refs):rect(s,.76,1.58+i*.95,11.8,.78,'152122',LINE);txt(s,t,.98,1.68+i*.95,11.35,.59,11,WHITE)
#21 references 2
s=base('13 / REFERENCES 02','Project records and design inspiration','Visual direction takes cues from color-led product storytelling and editorial product launches, using only PlumoRing renders.')
refs=['[6] PlumoRing AI source repository. https://github.com/bhuvanteja-0722/PlumoRingAi','[7] Oura. “Ring True to You With Oura Ring 4 Ceramic.” Official product campaign, 2025. https://ouraring.com/blog/oura-ring-4-ceramic-brand-campaign/','[8] BUCK. “Oura Ring True to You.” 3D campaign case study. https://www.buck.co/work/oura-ring-true-to-you','[9] Local project files: README.md, DATASET_PLAN.md, MODEL_INTEGRATION.md and models/*_metrics.json.']
for i,t in enumerate(refs):
 y=1.72+i*1.0;rect(s,.8,y,11.7,.78,'152122',LINE);txt(s,t,1.02,y+.08,11.25,.60,11,WHITE)
# note on inspiration
rect(s,.8,6.25,11.7,.53,'263C37','263C37');txt(s,'Design reference: color-led product worlds, hero imagery and concise feature storytelling; all ring images here are original PlumoRing app renders.',1.0,6.3,11.2,.4,10,GOLD,True)
R.save(OUT/'PlumoRingAI_Project_Deck.pptx')
print('Saved',len(R.slides),'template-aligned slides')
