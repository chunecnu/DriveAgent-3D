"""Exercise public task controls on desktop. GPT calls require the explicit --gpt flag."""
from playwright.sync_api import sync_playwright
from urllib.parse import urlsplit
import sys,pathlib,os
live='--public' in sys.argv
base='https://chunecnu.github.io/DriveAgent-3D/' if live else 'http://127.0.0.1:18367/'
out=pathlib.Path(os.getenv('DESKTOP_CHECKS','/tmp/driveagent-task-checks'))
out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as w:
 browser=w.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome',args=['--disable-dev-shm-usage','--disable-background-networking','--disable-sync','--disable-extensions','--no-first-run'])
 p=browser.new_page(viewport={'width':1440,'height':900},accept_downloads=True)
 p.set_default_timeout(72000 if live else 17000)
 errors=[];hosts=set()
 p.on('pageerror',lambda e:(print('JS Error',str(e)[:210],e.stack[:310]),errors.append(str(e))))
 p.on('request',lambda r:hosts.add(urlsplit(r.url).hostname))
 p.on('response',lambda r:print('HTTP failure',r.status,r.url[:98]) if r.status>=400 else None)
 def snap(name):p.screenshot(path=out/(name+'.png'))
 def ready():
  p.wait_for_function("document.querySelector('#tsend')?.disabled===false && document.querySelector('#tcount')?.textContent.length>0")
  print(p.inner_text('#tframe'),p.inner_text('#tcount'),p.inner_text('#tresult'))
 def go(name):
  p.locator('#taskNav a[href$="/'+name+'"]').click()
  p.wait_for_selector('#taskNav a[href$="/'+name+'"][aria-current=page]'); ready();snap(name)
 def ask(text):
  n=p.locator('#tturn details').count()
  p.fill('#ttext',text)
  p.click('#tsend')
  p.wait_for_function('!document.querySelector("#tsend").disabled',timeout=180000)
  v=p.locator('#tturn .dreply').last.inner_text()
  print('GPT',v[:220]);assert p.locator('#tturn details').count()>n
  return v
 try:
  p.goto(base+'#workbench/seg',wait_until='domcontentloaded',timeout=60000)
  ready();snap('initial')
  assert '34,720' in p.inner_text('#tcount')
  p.click('#tmany');p.click('#tnone')
  for s in ('scene-0001','scene-0003'):p.locator('#tgrid [value="'+s+'"]').check()
  p.fill('#tlo','1');p.fill('#thi','2');p.click('#tmodal button[type=submit]');ready()
  assert p.locator('#tposition').get_attribute('max')=='3'
  p.click('#tplay');p.wait_for_function("document.getElementById('tposition').value==='3'");ready()
  assert '0003' in p.inner_text('#tframe')
  go('fusion')
  p.locator('#taskPanel summary').first.click()
  for t in ('car','truck'):p.locator('[name=tc][value="'+t+'"]').check()
  ready()
  go('joint');p.select_option('#tpaint','all');p.select_option('#tlayer','boxes');p.click('#tnext');ready()
  assert '联合分割' in p.inner_text('#tdetails')
  go('boxes')
  p.select_option('#tmodel','BEVFusion');ready()
  assert 'CenterPoint' in p.inner_text('#tdetails')
  go('track');p.click('#tworst');ready()
  assert '39' in p.inner_text('#tframe')
  if '--gpt' in sys.argv:assert '39' in ask('这一辆车跟踪误差最大的时刻是哪一帧，中心误差具体多少米？')
  go('occ');p.select_option('#tmodel','CONet');ready();p.select_option('#tpaint','all');p.select_option('#tcls','3');ready()
  assert 'IoU' in p.inner_text('#tdetails');snap('voxel')
  go('future');p.click('#tnext');ready();assert '四帧合并' in p.inner_text('#tdetails')
  go('qa')
  if '--gpt' in sys.argv:
   ask('只用这一帧的标注，距离我最近的三个目标是什么？水平距离是多少？')
   p.click('#tnext');ready()
   ask('现在这一帧呢？最近的还是同一个吗？对比两帧。')
  if live and '--shards' in sys.argv:
   assert p.locator('#tscene option').count()==850
   if '--gpt' in sys.argv:
    other=p.locator('#tscene option').nth(800).get_attribute('value')
    ask(f'换到 {other} 的第 2 帧，列出离我最近的三个真值目标和水平距离。')
    assert p.inner_text('#tcontext')==other+' / 2'
   for index in (200,400,600,800,849):
    scene=p.locator('#tscene option').nth(index).get_attribute('value')
    p.select_option('#tscene',index=index);ready()
    assert p.inner_text('#tcontext')==scene+' / 1'
    print('verified shard',index,scene,p.inner_text('#tcount'))
  print('hosts',sorted(x for x in hosts if x))
  if live:assert all(not h or h=='chunecnu.github.io' or h.endswith('.driveagent-3d.workers.dev') for h in hosts)
  assert not errors
  print('PASS')
 finally:
  snap('last')
  browser.close()
