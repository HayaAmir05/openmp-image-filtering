import csv, statistics as st
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import simpleSplit,ImageReader
from reportlab.pdfgen.canvas import Canvas

import os, subprocess
cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), 'Linux CPU')
compiler = subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()
rows=list(csv.DictReader(open('project/timings.csv')))
if len(rows) != 25 or any(r.get('passes') != '40' or r.get('images') != '100' for r in rows):
    raise SystemExit('Run bash run.sh report to collect all five rounds of the 100-image, 40-pass experiment.')
modes=[0,1,2,4,8]
def median(n,col):return st.median(float(r[col]) for r in rows if int(r['threads'])==n)
t=[median(n,'filter_s') for n in modes]
tot=[median(n,'total_s') for n in modes]
sp=[t[0]/v for v in t]
eff=[100*s/max(n,1) for s,n in zip(sp,modes)]
labels=['Seq','1','2','4','8']
fig,axes=plt.subplots(1,3,figsize=(9,2.55))
for ax,v,title in zip(axes,[t,sp,eff],['Filtering time (s)','Speedup (×)','Efficiency (%)']):
 start=int(title.startswith('Efficiency'))
 ax.bar(labels[start:],v[start:],color=['#304764' if l=='Seq' else '#147f80' for l in labels[start:]])
 ax.set_title(title,fontsize=12);ax.set_xlabel('Threads');ax.spines[['top','right']].set_visible(False)
fig.tight_layout();fig.savefig('project/scaling.png',dpi=160);plt.close()
c=Canvas('Project_Report.pdf',pagesize=A4);w,h=A4
c.setTitle('Parallel Image Filtering Using OpenMP')
ink='#192f45'; teal='#087979'
def color(v):c.setFillColor(HexColor(v))
def line(txt,x,y,size=11,font='Helvetica',col=ink):
 color(col);c.setFont(font,size);c.drawString(x,y,txt)
def para(s,y):
 for l in simpleSplit(s,'Helvetica',11,496):
  line(l,50,y);y-=16
 return y-7
def head(s,y):line(s,50,y,19,'Helvetica-Bold',teal);return y-24
def frame(n):
 line('PDC   /   SEMESTER PROJECT',50,803,10,'Helvetica-Bold',teal)
 line('Parallel image filtering   /   '+str(n),50,30,9)
def pic(path,x,top,width,maxh=1000):
 im=Image.open(path);scale=min(width/im.width,maxh/im.height);iw=im.width*scale;ih=im.height*scale
 c.drawImage(ImageReader(im),x,top-ih,width=iw,height=ih);return top-ih
frame(1)
line('Parallel Image Filtering Using OpenMP',50,752,25,'Helvetica-Bold')
line('Maira Qazi  23K-3037     /     Haya Amir  23K-0600     /     Ghina Durrani  23K-3020',50,725,10)
y=head('Abstract',673)
y=para(f'This project measures how much faster three grayscale image filters run when CPU threads share the rows of an image. We used 100 synthetic images with 40 passes per filter and compared each parallel output with a sequential reference. All pixel comparisons passed. The fastest median filtering time was {min(t):.3f} s across the full batch, compared with {t[0]:.3f} s sequentially.',y)
y=head('Introduction',y-19)
y=para('A grayscale image is a grid of brightness values. A filter visits each pixel and calculates a new brightness from its neighbors. Repeating that operation across billions of pixels gives several CPU workers enough work to share. Our question was how filtering time and whole-batch time change as the number of OpenMP threads increases.',y)
y=head('Dataset Description',y-19)
y=para('We used the batch option in the proposal to limit memory usage. Each of the 100 generated PNG files contains 2,048 × 2,048 eight-bit grayscale pixels. One batch holds 419,430,400 pixels. Every image combines a diagonal brightness ramp, vertical stripes and alternating square blocks. Its index shifts the pattern. The generator is deterministic, so every group can recreate the same inputs.',y)
y=para('Each trial applies three filters to each original, 40 times apiece. Each pass reads the original again. This gives 4,000 image-processing jobs from 100 distinct files and makes elapsed filtering time easier to observe. A separate Grace Hopper portrait from the Matplotlib sample collection illustrates how the filters look on a photograph.',y)
pic('dataset/pattern_000.png',50,y-3,150,150)
line('pattern_000.png',222,y-45,13,'Helvetica-Bold')
line('Dark and bright boundaries expose edge responses.',222,y-65,10)
line('Smooth regions show where brightness changes slowly.',222,y-82,10)
c.showPage();frame(2)
y=head('Methodology',757)
y=para('1. Copy the source image to the output. Visit only interior pixels. The one-pixel border keeps its original values because its 3 × 3 neighborhood extends outside the image.',y)
y=para('2. Apply the same C++ row function in both versions. Blur averages nine values using integer division. Sharpen computes five times the center minus its four immediate neighbors. Edge detection takes the absolute difference between four times the center and the sum of those neighbors. Clamp the result to the 0-255 brightness range.',y)
y=para('3. Compare all parallel outputs with sequential outputs pixel by pixel. Then run five timed trials per configuration. Shuffle configuration order within each round using seed 21. Measure elapsed wall time and use the median, the middle of the five readings.',y)
y=para('Filtering time sums all 12,000 calls to the C++ kernel, including the Python call overhead. Total time covers loading, buffer copies, filtering and SHA-256 verification of the final pass. Dataset generation, the initial correctness pass and photo export are separate from each timed trial.',y)
y=head('Implementation',y-13)
y=para('In filters.cpp, cross adds the four direct neighbors. For a center of 50 surrounded by eight values of 10, blur gives 130 / 9 = 14 after truncation, sharpen gives 250 - 40 = 210, and edge detection gives |200 - 40| = 160. These values provide a small worked example of the kernel arithmetic.',y)
y=pic('math.png',50,y,475,178)
line('Figure 1. Pixel calculations in filters.cpp, lines 13-25.',50,y-16,9)
y=pic('threads.png',50,y-32,475,112)
line('Figure 2. The OpenMP directive at line 35 divides the row loop among threads.',50,y-15,9)
c.showPage();frame(3)
y=head('Implementation (continued)',760)
y=para('The input is shared and read-only. Static scheduling assigns groups of rows to threads before the loop runs. Even at the boundary between two groups, a thread can read a neighbor from the original image. Each output pixel has one writer, so the calculation needs no lock. The implicit barrier at the end waits for all rows before Python checks the result.',y)
y=head('Results',y-14)
y=para(f'Benchmark environment: Linux, {cpu}, {len(os.sched_getaffinity(0))} available logical CPUs, GCC {compiler} with -O3 and -fopenmp. Values below are medians across five trials. Speedup divides the sequential kernel median by the chosen kernel median. Efficiency divides speedup by the thread count.',y)
ys=y-4
for i,row in enumerate([['Mode','Filter (s)','Total (s)','Speedup','Efficiency']]+[[('Seq' if n==0 else str(n)+' thread'+('s' if n>1 else '')),f'{t[k]:.3f}',f'{tot[k]:.3f}',f'{sp[k]:.2f}x',f'{eff[k]:.1f}%' if n else 'baseline'] for k,n in enumerate(modes)]):
 if i%2==0:color('#e8f2f2');c.rect(50,ys-6,495,21,fill=1,stroke=0)
 for x,v in zip([56,160,251,343,437],row):line(v,x,ys,10,'Helvetica-Bold' if i==0 else 'Helvetica')
 ys-=22
y=pic('project/scaling.png',50,ys-10,495)
y=para('All 1,200 parallel image/filter/thread combinations passed full-array comparison in the validation pass. Each final-pass output also matched the SHA-256 digest of its sequential reference. The accompanying timings.csv records all 25 runs and the breakdown by filter.',y-16)
c.showPage();frame(4);y=head('Results (continued)',758)
y=para('The same portrait crop is shown at the same scale in each panel. Blur softens small details. Sharpen increases local contrast. Edge detection makes sudden changes bright and leaves smooth regions dark.',y)
for i,name in enumerate(['Original','Blur','Sharpen','Edges']):
 path='project/samples/grace_hopper'+('.jpg' if i==0 else '_'+name.lower()+'.png')
 im=Image.open(path).convert('L');cx,cy=im.width//2,im.height//3
 im=im.crop((cx-64,cy-64,cx+64,cy+64));x=50+125*i
 c.drawImage(ImageReader(im),x,y-114,114,114);line(name,x,y-130,10,'Helvetica-Bold')
y=head('Observations and Conclusion',y-180)
k=1+int(np.argmin(t[1:]))
y=para(f'The fastest parallel configuration requested {modes[k]} threads. It took {t[k]:.3f} s versus {t[0]:.3f} s sequentially, a {sp[k]:.2f}x speedup and {eff[k]:.1f}% efficiency. Each thread performs fewer rows, but the workers still share memory bandwidth and incur scheduling costs. These are plausible limits on scaling; the experiment did not measure them separately.',y)
y=para(f'For the same two configurations, total batch time changed from {tot[0]:.3f} s to {tot[k]:.3f} s. Loading PNGs, copying output buffers and hashing the results still run outside the parallel row loop. This explains why the filtering speedup alone cannot predict how long the complete program takes.',y)
y=para('Parallelizing independent output rows preserved identical pixels. The measurements apply to this synthetic dataset and host. A laptop with different CPU resources and background activity can produce different timings. The included photo demonstrates appearance only.',y)
c.save()
