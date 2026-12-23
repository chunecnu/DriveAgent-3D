"""Opt-in, billable check of the public examples on real GitHub Pages. Evidence goes outside the repository."""
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
import argparse, json, time, os
root=Path(__file__).resolve().parents[1]/'docs'
cli=argparse.ArgumentParser()
cli.add_argument('--gpt',action='store_true',required=True)
cli.add_argument('--only',nargs='+',default=[])
cli.add_argument('--slots',nargs='+',type=int,default=[0,1,2])
cli.add_argument('--no-follow',action='store_true')
options=cli.parse_args()
items=json.loads((root/'app/quick.json').read_text())
base='https://chunecnu.github.io/DriveAgent-3D/'
out=Path(os.getenv('DESKTOP_CHECKS','/tmp/driveagent-real-tests'))
out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as w:
 b=w.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome',args=['--disable-dev-shm-usage','--disable-background-networking','--disable-sync','--disable-extensions','--no-first-run'])
 p=b.new_page(viewport={'width':1440,'height':900})
 p.set_default_timeout(90000)
 errors=[];hosts=set()
 p.on('request',lambda r:hosts.add(urlsplit(r.url).hostname))
 p.on('pageerror',lambda e:errors.append(str(e)))
 def ready():
  p.wait_for_function("""()=>{const [a,b]=document.querySelector('#pointCount').textContent.split(' / ');return b&&a===b.split(' ')[0]}""")
 def ask(item,n,question):
  key=item['key']; led=p.locator('#dvturn details').count()
  before=p.inner_text('#dvcontext'); t=time.monotonic()
  if n<3:
   button=p.locator('#dvquick button').nth(n)
   assert button.text_content()==question,(button.text_content(),question)
   button.click()
  else:
   p.fill('#dvtext',question);p.click('#dvsend')
  p.wait_for_function("!document.querySelector('#dvsend').disabled",timeout=185000)
  answer=p.locator('#dvturn .dreply').last.text_content()
  details=p.locator('#dvturn details')
  if details.count()<=led:
   print('ERROR',key,n,answer[:135]);errors.append([key,n,answer[:145]]);return
  tool=json.loads(p.locator('#dvturn details pre').last.text_content())
  e=tool['evidence'];where=p.locator('#dvcontext').text_content()
  assert 'gpt-6.3-astra' in p.locator('#dvturn .dbasis').last.text_content()
  record=dict(query=question,answer=answer,before=before,after=where,**tool)
  (out/(key+'-'+str(n)+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=1))
  print(key,n,round(time.monotonic()-t,1),tool['plan'],where,answer[:115].replace('\n',' '))
  if n==3 and str(e.get('current',{}).get('frame'))!=where.split(' / ')[1].split(' ')[0]:errors.append([key,n,'frame drift'])
  if key=='compare' and n==1:
   assert before==where and (e.get('count'),e.get('uniqueScenes'))==(109,42), (before,where,e.get('count'),e.get('uniqueScenes'))
  if tool['plan']['action']=='report':
   p.wait_for_selector('#saveHTML:enabled')
   p.locator('#exports [data-nav=studio]').click()
   p.wait_for_selector('#workspace:visible')
  time.sleep(1)
 try:
  p.goto(base+'#home',wait_until='domcontentloaded')
  for item in items:
   k=item['key']
   if options.only and k not in options.only:continue
   p.locator('#dvcases [data-open="'+k+'"]').click()
   p.wait_for_function("s=>document.getElementById('dvcontext').textContent.includes(s)",arg=item['scene']+' / '+str(item['focus'])+' ')
   ready()
   if k=='rider':
    p.click('#rectpick');bounds=p.locator('#dvcloud').bounding_box()
    x=bounds['x'];y=bounds['y']
    p.mouse.move(x+100,y+90);p.mouse.down();p.mouse.move(x+bounds['width']*.75,y+bounds['height']*.75,steps=6);p.mouse.up()
    p.wait_for_selector('#rectinfo:visible');print('region',p.inner_text('#rectinfo'));p.click('#rectpick')
   for n in options.slots:ask(item,n,item['prompts'][0][n])
   if not options.no_follow:
    before=p.inner_text('#dvcontext')
    pos=p.locator('#dvrange')
    btn='prev' if pos.input_value()==pos.get_attribute('max') else 'next'
    p.locator('[data-do='+btn+']').click();ready()
    assert p.inner_text('#dvcontext')!=before,(item['key'],before)
    ask(item,3,'刚才我切换了一帧，只核对现在画面中的这个目标。请列出当前帧号、真值点、命中点、漏分点，并对比前一帧。')
   p.locator('button.dlogo').click()
  print('hosts',sorted(s for s in hosts if s))
  assert all(not h or h=='chunecnu.github.io' or h.endswith('.driveagent-3d.workers.dev') for h in hosts)
  assert not errors,errors
  print('PASS')
 finally:
  p.screenshot(path=out/'last.png')
  b.close()
