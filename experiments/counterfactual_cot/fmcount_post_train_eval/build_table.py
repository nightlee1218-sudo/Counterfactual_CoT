from pathlib import Path
import json
from html import escape
r=json.loads(Path('bagel-count-trace-direction.json').read_text())['cells']
fonts='Times New Roman, Songti SC, serif'
out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="400" viewBox="0 0 1100 400"><rect width="1100" height="400" fill="white"/><g font-family="{fonts}" fill="#111">']
def text(x,y,t,size=19,bold=False,anchor='middle'):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(t))}</text>')
def line(y,w):
 out.append(f'<path d="M 54 {y} H 1046" stroke="#111" stroke-width="{w}"/>')
xs=(110,240,380,505,625,733,845,972)
text(550,40,'数量词信号干预：自然计数与相对自替换对照的逐图结果',23,True)
line(65,2)
for x,t in zip(xs,['模型','替换方向','自然确数','向目标靠近','持平','远离','有歧义','未知']):
 text(x,97,t,18)
line(112,1)
for i,(arm,direction) in enumerate((a,b) for a in ('base','10K') for b in ('3_to_4','4_to_3')):
 v=r[arm][direction]; q=v['number_vs_self']; row=('Base' if arm=='base' else '10K',direction.replace('_to_','→'),f"{v['natural_exact']['confirmed']}/33",*[q[k] for k in ('closer','tie','farther','ambiguous','unknown')])
 assert sum(row[3:])==33
 for j,(x,t) in enumerate(zip(xs,row)): text(x,148+42*i,t,20,arm=='10K' and j in (2,4))
line(294,2)
text(55,329,'每格 33 对：11 个场景 × 3 个种子；控制初始噪声与其余提示内容。',18,False,'start')
text(55,357,'自然确数指原提示指定的数量；靠近、持平和远离按替换后的目标数量判定。',18,False,'start')
Path('direction-table.svg').write_text(''.join(out)+'</g></svg>',encoding='utf-8')
