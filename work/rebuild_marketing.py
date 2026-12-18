from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'deliverables';A=O/'assets';P=Presentation();P.slide_width=Inches(13.333);P.slide_height=Inches(7.5)
BG='0D1415';PANEL='172324';LINE='344849';W='F4F2EA';M='B7C3BF';TEAL='7BD2BE';GOLD='D8B76E';
def C(x):return RGBColor.from_string(x)
def box(s,x,y,w,h,f=PANEL,l=LINE,rounded=True):
 q=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));q.fill.solid();q.fill.fore_color.rgb=C(f);q.line.color.rgb=C(l);q.line.width=Pt(.8);return q
def text(s,t,x,y,w,h,z=16,c=W,b=False,align=PP_ALIGN.LEFT):
 q=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));f=q.text_frame;f.clear();f.word_wrap=True;f.margin_left=f.margin_right=Inches(.03);f.margin_top=f.margin_bottom=Inches(.02);f.vertical_anchor=MSO_ANCHOR.MIDDLE
 for i,l in enumerate(t.split('\n')):
  p=f.paragraphs[0] if i==0 else f.add_paragraph();p.text=l;p.alignment=align
  for r in p.runs:r.font.name='Aptos';r.font.size=Pt(z);r.font.bold=b;r.font.color.rgb=C(c)
 return q
def image(s,path,x,y,w,h):
 p=A/path
 if p.exists():
  im=Image.open(p);k=min(w/im.width,h/im.height);ww=im.width*k;hh=im.height*k;s.shapes.add_picture(str(p),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
def slide(n,k,title,sub=''):
 s=P.slides.add_slide(P.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=C(BG);text(s,k.upper(),.58,.22,11,.24,9,TEAL,True);text(s,title,.58,.54,12.0,.62,27,W,True)
 if sub:text(s,sub,.62,1.19,11.8,.34,11,M)
 r=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(.58),Inches(7.08),Inches(12.18),Inches(.012));r.fill.solid();r.fill.fore_color.rgb=C(LINE);r.line.fill.background();text(s,'PLUMORING AI  /  CONCEPT COLLECTION',.6,7.12,8,.2,7,M,True);text(s,f'{n:02}',12.1,7.1,.55,.22,9,TEAL,True,PP_ALIGN.RIGHT);return s
def card(s,x,y,w,h,k,t,accent=TEAL,ts=13,bs=13):
 box(s,x,y,w,h);text(s,k,x+.2,y+.15,w-.4,.28,ts,accent,True);text(s,t,x+.2,y+.56,w-.4,h-.68,bs,M)
# Hero
s=P.slides.add_slide(P.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=C('101515');box(s,7.25,.35,5.45,6.55,'14201E','14201E')
for yy,fn,label,accent in [(.66,'ring_athena.png','ATHENA  /  AMETHYST','C990E8'),(2.74,'ring_gold.png','AURELIA  /  GOLD',GOLD),(4.82,'ring_batman.png','DARK KNIGHT  /  BLACK & GOLD','F1C846')]:
 box(s,7.62,yy,4.68,1.72,'101A1A','263838');image(s,fn,7.78,yy+.08,4.36,1.28);text(s,label,7.85,yy+1.39,4.22,.22,8,accent,True,PP_ALIGN.CENTER)
text(s,'PLUMORING AI  /  DESIGN CONCEPT',.76,.5,6.2,.3,10,TEAL,True);text(s,'Wearable research,\nmade tangible.',.76,1.26,6.6,1.65,37,W,True);text(s,'Eight ring identities. One transparent research experience.',.82,3.25,5.95,.7,18,M);text(s,'A concept showcase for students, educators and research teams.',.82,4.2,5.8,.8,14,W);text(s,'NOT FOR SALE  /  NOT A MEDICAL PRODUCT',.82,6.22,6.1,.32,10,GOLD,True)
#2 big idea
s=slide(2,'01 / Campaign idea','A beautiful concept deserves an honest story.','Positioning hypothesis: make the ring and the evidence visible in the same experience.')
card(s,.78,1.85,3.8,2.55,'THE TENSION','People see a polished wearable and may assume its health claims are already proven.',GOLD)
card(s,4.77,1.85,3.8,2.55,'THE PROMISE','Explore the design, then inspect what current research can—and cannot—support.',TEAL)
card(s,8.76,1.85,3.8,2.55,'THE PROOF','Eight designs, a working local site, public-data experiments and explicit limitations.', '8CC8E8')
text(s,'Campaign line',.92,5.1,2.0,.3,10,TEAL,True);text(s,'Eight identities. One honest question: what can the data really tell us?',.92,5.48,11.3,.75,22,W,True)
#3 visual universe
s=slide(3,'02 / The collection','Eight finishes, each with its own visual world.','Every ring image below is rendered by the PlumoRing AI application.')
names=['AURELIA GOLD','ONYX','DOOMSDAY','RED / BLACK','ARCTIC','ROSE','ATHENA','BATMAN / DARK KNIGHT'];files=['gold','onyx','doomsday','red','arctic','rose','athena','batman'];acc=['D8B76E','BAC6C2','83B393','F27273','8CC8E8','E8AABC','C990E8','F1C846']
for i in range(8):
 x=.62+(i%4)*3.17;y=1.68+(i//4)*2.48;box(s,x,y,2.91,2.3,'111A1A',LINE);image(s,f'ring_{files[i]}.png',x+.08,y+.07,2.75,1.55);text(s,names[i],x+.15,y+1.67,2.62,.25,10,acc[i],True);text(s,['Gold / jade','Graphite / silver','Armor / emerald','Satin black / red','Midnight / ice','Blush / rose metal','Amethyst / rose gold','Black / gold'][i],x+.15,y+1.96,2.6,.22,9,M)
#4 signature trio
s=slide(4,'03 / Signatures','Special editions that reward a closer look.','Three distinct silhouettes, with raised emblem concepts visible in the interactive viewer.')
for j,i in enumerate([6,2,7]):
 x=.8+j*4.18;box(s,x,1.75,3.72,4.45,'14201F');image(s,f'ring_{files[i]}.png',x+.2,1.95,3.32,2.35);text(s,names[i],x+.24,4.45,3.2,.3,13,acc[i],True);text(s,['Faceted amethyst crest with rose-gold bridges.','Armor-inspired form with an original mask-like crest.','Matte-black finish with an original raised bat-inspired emblem.'][j],x+.24,4.95,3.18,.85,12,M)
#5 journey
s=slide(5,'04 / Experience','From the ring, into the research.','The website connects design exploration to the evidence behind the concept.')
for i,(fn,head,body) in enumerate([('website_ring_anatomy.png','01  EXPLORE','Choose a finish; rotate and inspect the assembly.'),('website_check_chat.png','02  ASK','Review a bounded ICU experiment and ask research questions.'),('website_study_view.png','03  UNDERSTAND','See how cohorts, sensors and outcomes differ.')]):
 x=.66+i*4.23;box(s,x,1.72,3.88,3.98,'111A1A',LINE);image(s,fn,x+.12,1.86,3.64,2.9);text(s,head,x+.18,4.88,3.52,.3,11,TEAL,True);text(s,body,x+.18,5.22,3.48,.42,10,M)
#6 what people see
s=slide(6,'05 / Message hierarchy','Lead with the experience. Explain the evidence.','A sequence designed to be memorable and accurate at the same time.')
for i,(h,b) in enumerate([('01  SEE THE OBJECT','A set of original 3D ring designs.'),('02  EXPLORE THE DETAILS','Interactive assembly and educational anatomy.'),('03  FOLLOW THE DATA','Public studies, tasks, metrics and boundaries.'),('04  ASK WHAT COMES NEXT','A prospective ring study with reference measures.')]):
 y=1.65+i*1.12;box(s,.9,y,11.5,.86,'152222',LINE);text(s,h,1.18,y+.18,3.1,.43,13,TEAL,True);text(s,b,4.5,y+.18,7.55,.43,14,W)
#7 audience
s=slide(7,'06 / Audience hypothesis','Who is this concept for today?','This is a positioning hypothesis for interviews, not evidence of market demand.')
for i,(a,b) in enumerate([('STUDENTS','Explore a wearable concept and see what model metrics mean.'),('EDUCATORS','Demonstrate evidence quality and responsible communication.'),('WEARABLE DESIGNERS','Discuss finish, form and interaction details.'),('RESEARCH TEAMS','Review public-data gaps and define a feasible next study.')]):
 x=.8+(i%2)*6.0;y=1.8+(i//2)*2.05;card(s,x,y,5.52,1.62,a,b,[GOLD,TEAL,'8CC8E8','C990E8'][i])
#8 campaign creative concept
s=slide(8,'07 / Creative concept','“Signals in context”','A visual campaign system: each finish gets its own palette; every story ends with the evidence boundary.')
box(s,.85,1.72,5.2,4.55,'14201F');image(s,'ring_rose.png',1.1,1.95,4.7,2.7);text(s,'ROSE  /  06',1.2,4.65,4.2,.28,11,'E8AABC',True);text(s,'A finish is a point of view.\nA dataset is a specific question.',1.2,5.0,4.45,.8,16,W,True)
card(s,6.55,1.78,5.55,1.2,'SHORT VIDEO','Open on one color world; rotate the ring; reveal the evidence card.',TEAL)
card(s,6.55,3.24,5.55,1.2,'SOCIAL CAROUSEL','Slide 1: design. Slide 2: measured signal. Slide 3: what remains unknown.',GOLD)
card(s,6.55,4.7,5.55,1.2,'CLASSROOM DEMO','Invite people to explore one ring and one dataset, then compare their limits.','8CC8E8')
#9 evidence positive/negative
s=slide(9,'08 / The proof','Show the result and its limits together.','The strongest story is specific about the task—and transparent about what it does not show.')
card(s,.8,1.82,5.6,2.0,'WHAT WE CAN SHOW','A patient-separated ICU chart experiment achieved ROC-AUC 0.8039 on the SepsisLabel early-warning task.',TEAL,14)
card(s,6.75,1.82,5.6,2.0,'WHAT WE CANNOT CLAIM','It uses ICU records—not ring signals—and its raw score is uncalibrated. It is not a diagnosis.',GOLD,14)
image(s,'task_metrics.png',2.0,4.1,8.0,2.45);text(s,'Other task metrics belong to different cohorts and labels; they are not a common performance ranking.',9.15,4.75,3.0,1.0,12,M,True)
#10 activation
s=slide(10,'09 / Activation plan','Start as a showcase, learn before promoting.','A realistic concept campaign with no purchase claim or false clinical promise.')
for i,(h,b) in enumerate([('01  SHOW','Run a short guided walkthrough of the 3D ring, themes and study pages.'),('02  LISTEN','Ask students, educators and researchers what was clear or confusing.'),('03  MEASURE','Track page discovery, task completion, claim comprehension and accessibility.'),('04  IMPROVE','Revise the interface and research story from feedback; publish limitations plainly.')]):
 y=1.65+i*1.08;box(s,.88,y,11.55,.82,'152222',LINE);text(s,h,1.16,y+.15,2.0,.42,13,TEAL,True);text(s,b,3.45,y+.15,8.55,.42,13,W)
#11 safe claims
s=slide(11,'10 / Claim guardrails','A strong concept story stays precise.','Use language that people can trust after they have seen the demo.')
card(s,.84,1.78,5.55,3.65,'SAY','“Interactive ring design concept”\n\n“Research workspace using public datasets”\n\n“ICU model scores a dataset label”',TEAL,14,14)
card(s,6.8,1.78,5.55,3.65,'DO NOT SAY','“The ring detects sepsis”\n\n“Medical-grade disease screening”\n\n“Your personal disease probability”',GOLD,14,14)
text(s,'No verified ring hardware, public deployment, clinical validation, market demand or sales plan is established.',1.1,5.92,11,.45,12,M,True)
#12 roadmap / CTA
s=slide(12,'11 / Next step','Bring the concept into a research conversation.','A practical invitation for the classroom: help define what a credible ring study must measure.')
image(s,'actual_theme_collection.png',.72,1.68,6.3,3.75);card(s,7.38,1.78,4.95,1.25,'ASK','Which ring-compatible signals need reference measurements?',TEAL);card(s,7.38,3.3,4.95,1.25,'PLAN','How long should participants wear the device, and for what outcome?',GOLD);card(s,7.38,4.82,4.95,1.25,'INVITE','Explore the local prototype and review the evidence boundaries.', '8CC8E8',13)
#13 references
s=slide(13,'12 / Sources','Research and creative references','Campaign references informed the visual approach; all PlumoRing product visuals are original application renders.')
refs=['[1] Oura. “Ring True to You With Oura Ring 4 Ceramic.” The Pulse, 2025. ouraring.com/blog/oura-ring-4-ceramic-brand-campaign/','[2] BUCK. “Oura Ring True to You.” 3D product campaign case study. buck.co/work/oura-ring-true-to-you','[3] PhysioNet/CinC Challenge 2019 Sepsis dataset. physionet.org/content/challenge-2019/1.0.0/','[4] PlumoRing AI project source repository. github.com/bhuvanteja-0722/PlumoRingAi']
for i,r in enumerate(refs):box(s,.85,1.75+i*1.04,11.55,.78,'152222',LINE);text(s,r,1.08,1.85+i*1.04,11.1,.58,12,W)
P.save(O/'PlumoRingAI_Marketing_Deck.pptx');print('Saved',len(P.slides),'marketing slides')
