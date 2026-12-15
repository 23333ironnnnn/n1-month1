"""从日志和对照记录绘制四张图。需要 Pillow，非 Mac 可通过环境变量 CJK_FONT 指定中文字库。"""
from pathlib import Path
import csv
from functools import lru_cache
import os
from PIL import Image, ImageDraw, ImageFont
folder=Path(__file__).resolve().parents[1]/"figures"
folder.mkdir(exist_ok=True)
root=folder.parents[1]
def read(file):
    with (root/file).open() as f:
        return list(csv.DictReader(f))
ink='#152E47'
muted='#4B6378'
grid='#D8E2E8'
teal='#00786E'
orange='#C45621'
blue='#345BB4'
purple='#7A4292'
@lru_cache(None)
def font(px,bold):
    weight='Medium' if bold else 'Light'
    paths=[os.getenv('CJK_FONT'),f'/System/Library/Fonts/STHeiti {weight}.ttc',
           'C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    for file in paths:
        if file and Path(file).is_file():
            return ImageFont.truetype(file,px)
    raise FileNotFoundError('请设置 CJK_FONT 为可用的中文字体路径')
def txt(x,y,t,size=25,color=ink,align='lm',bold=False):
    draw.text((x,y),t,fill=color,font=font(size,bold),anchor=align)
def start(num,head,sub):
    global img,draw
    img=Image.new('RGB',(1600,920),'#FFFFFF')
    draw=ImageDraw.Draw(img)
    txt(72,49,'MONTH 1    /    '+num,23,teal,bold=True)
    txt(72,118,head,47,ink,bold=True)
    txt(72,185,sub,27,muted)
def finish(file,source):
    draw.line((72,812,1528,812),fill=grid,width=2)
    txt(72,859,source,23,muted)
    img.save(folder/file)
def lines(rows,series,steps,maximum):
    x=lambda s:130+1165*s/steps
    y=lambda v:716-425*v/maximum
    for i in range(0,maximum+1,20 if maximum==100 else 1):
        draw.line((130,y(i),1295,y(i)),fill=grid,width=2)
        txt(107,y(i),str(i)+('%' if maximum==100 else ''),23,muted,'rm')
    for i in range(0,steps+1,steps//4):
        txt(x(i),760,f'{i:,}',24,muted,'mm')
    txt(1459,760,'更新步数',23,muted,'mm')
    for j,(key,name,color) in enumerate(series):
        px=130+395*j
        draw.line((px,242,px+42,242),fill=color,width=6)
        txt(px+60,242,name,25,color,bold=True)
        points=[(x(int(r['step'])),y(float(r[key])*(100 if maximum==100 else 1))) for r in rows]
        draw.line(points,fill=color,width=5,joint='curve')
        for xx,yy in points: draw.ellipse((xx-5,yy-5,xx+5,yy+5),fill=color)
runs=[r for r in read('base/metrics.csv') if r['val_loss']]
a,b=runs[0],runs[-1]
start('01    TINYSTORIES','练了 2,000 步，验证损失从 %.4f 降到 %.4f'%(float(a['val_loss']),float(b['val_loss'])),'每 100 步用相同的抽样窗口检查一次。两条线越低，模型给正确编号的概率整体越高。')
lines(runs,[('train_loss','训练集评估损失',blue),('val_loss','验证集评估损失',orange)],2000,6)
for k,label,dy,co in [('train_loss','训练',34,blue),('val_loss','验证',-32,orange)]:
    v=float(b[k])
    yy=716-425*v/6
    draw.line((1295,yy,1328,yy+dy),fill=co,width=3)
    txt(1340,yy+dy,f'{label} {v:.4f}',26,co,bold=True)
finish('01_baseline.png','来源   base / metrics.csv     ·     共 21 个评估点     ·     每次每份数据抽 4,096 个目标位置')
rows=read('month-one/results/comparison.csv')
start('02    TINYSTORIES','三次对照里，去掉残差的影响最大','四组各练 2,000 步，使用相同的初始权重和训练窗口。横条表示验证损失，越短越好。')
names={'baseline':'完整模型','no_residual':'去掉残差','no_norm':'去掉归一化','no_position':'去掉位置嵌入'}
for i in range(4):
    xx=327+326*i
    draw.line((xx,263,xx,717),fill=grid,width=2)
    txt(xx,757,str(i),23,muted,'mm')
for i,r in enumerate(rows):
    yy=315+i*115
    val=float(r['val_loss'])
    color=[teal,orange,blue,blue][i]
    txt(294,yy,names[r['variant']],29,ink,'rm')
    xx=327+326*val
    draw.rectangle((327,yy-24,xx,yy+24),fill=color)
    txt(xx+20,yy,f'{val:.4f}',29,color,bold=True)
finish('02_architecture.png','来源   month-one / results / comparison.csv     ·     同一随机种子     ·     每组 4,096,000 个训练目标')

import json
def temperature(seed,arm):
    path=root/'temperature'/str(seed)/(arm+'.json')
    return json.loads(path.read_text())['step360']['val_loss']
start('03    ATTENTION','注意力分散后，两次验证损失的变化方向相反','从同一训练种子的第 310 步存档分组，再练 50 步。A 保持温度 1，B 只把末层注意力温度改成 2。')
for title,xpos in [('训练种子',100),('A 的验证损失',335),('B 的验证损失',604),('B 减 A',1015)]:
    txt(xpos,288,title,25,muted)
for i,seed in enumerate([2026,2027]):
    va,vb=temperature(seed,'A'),temperature(seed,'B')
    y=408+i*180
    draw.line((90,y-90,1490,y-90),fill=grid,width=2)
    txt(110,y,str(seed),36,ink,bold=True)
    txt(345,y,f'{va:.5f}',35)
    txt(615,y,f'{vb:.5f}',35)
    co=orange if vb>va else teal
    pos=1110+(vb-va)*22500
    draw.rectangle((min(1110,pos),y-20,max(1110,pos),y+20),fill=co)
    txt(1510,y,f'{vb-va:+.5f}',31,co,'rm',True)
draw.line((1110,340,1110,679),fill=ink,width=2)
txt(1110,716,'0',25,muted,'mm')
txt(900,716,'B 更低',24,teal,'mm')
txt(1310,716,'B 更高',24,orange,'mm')
finish('03_temperature.png','来源   temperature 目录下两个种子的 A.json 和 B.json     ·     每组使用相同的 128 个验证窗口')
start('04    TINYSTORIES','四组模型在相同预算下怎样学习？','每条线表示一组模型的验证损失。去掉残差的一组较早停在 3 左右，另外三组继续下降。')
series=[]
combined=[]
for j,(name,label,co) in enumerate([('base','完整模型',teal),('no-residual','去残差',orange),('no-norm','去归一化',purple),('no-position','去位置嵌入',blue)]):
    items=[r for r in read(name+'/metrics.csv') if r['val_loss']]
    if not j:combined=[dict(step=r['step']) for r in items]
    for row,src in zip(combined,items):
        assert src['step']==row['step']
        row[name]=src['val_loss']
    series.append((name,label,co))
lines(combined,series,2000,6)
for k,label,co in series:
    y=716-float(combined[-1][k])*425/6
    yy={'base':700,'no-norm':557,'no-position':609,'no-residual':497}[k]
    draw.line((1295,y,1360,yy),fill=co,width=3)
    txt(1372,yy,f'{float(combined[-1][k]):.4f}',27,co,bold=True)
finish('04_all_runs.png','来源   base、no-residual、no-norm、no-position 各自的 metrics.csv     ·     横轴为更新步数')
try:
    from reportlab.pdfgen import canvas
except ImportError:
    print('PNG files saved. Install reportlab for PDF export.')
else:
    for p in folder.glob('0*.png'):
        c=canvas.Canvas(str(p.with_suffix('.pdf')),pagesize=(960,552))
        c.setTitle(p.stem)
        c.drawImage(str(p),0,0,960,552)
        c.showPage()
        c.save()
