"""Desktop smoke test. Pass --public for the deployed Pages origin. --gpt is opt-in and billable."""
from playwright.sync_api import sync_playwright
import sys,pathlib,os
base='https://chunecnu.github.io/DriveAgent-3D/' if '--public' in sys.argv else 'http://127.0.0.1:18367/'
out=pathlib.Path(os.getenv('DESKTOP_CHECKS','/tmp/driveagent-checks'))
out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as w:
 browser=w.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome',args=['--disable-dev-shm-usage','--disable-background-networking','--disable-sync','--disable-extensions','--no-first-run'])
 page=browser.new_page(viewport={'width':1440,'height':900},accept_downloads=True)
 page.set_default_timeout(18000 if '--public' not in sys.argv else 62000)
 errors=[]
 page.on('pageerror',lambda e:(print('JS Error',str(e)[:230],e.stack[:300]),errors.append(str(e))))
 page.on('requestfailed',lambda r:print('network',r.failure,r.url[:80]))
 page.on('response',lambda r:print('HTTP failure',r.status,r.url[:90]) if r.status>=400 else None)
 def snap(name):
  page.screenshot(path=out/(name+'.png'))
  print(name,page.locator('#dvmsg').inner_text() if page.locator('#dvmsg').is_visible() else 'ok',page.locator('#trace').inner_text() if page.locator('#trace').count() else '-')
 def ready():
  page.wait_for_function("document.querySelector('#pointCount')?.textContent.includes(' / ')")
 def ask(s):
  n=page.locator('#dvturn details').count()
  page.fill('#dvtext',s)
  page.click('#dvsend')
  page.wait_for_function('!document.querySelector("#dvsend").disabled',timeout=180000)
  print('GPT',page.locator('#dvturn .dreply').last.inner_text()[:240])
  assert page.locator('#dvturn details').count()>n
 try:
  page.goto(base+'#home',wait_until='domcontentloaded',timeout=60000)
  page.wait_for_selector('[data-open="rider"]')
  page.wait_for_function("document.querySelector('#dvhero')?.dataset.loaded==='true' && document.querySelector('#dvhero').width>500")
  snap('home')
  page.locator('[data-open="compare"]').first.click()
  ready();snap('review')
  assert '13' in page.inner_text('#trace')
  assert '109' in page.locator('#results h2').inner_text()
  page.click('#worst');ready()
  print('worst',page.inner_text('#dvframe'))
  assert '24' in page.inner_text('#dvframe')
  page.click('#dvb [data-frame]:has-text("27")');ready()
  assert '15' in page.inner_text('#trace')
  page.select_option('#model',index=2);page.wait_for_function("document.querySelector('#trace').textContent.includes('命中 5')");ready()
  page.click('[data-tab="groups"]');page.select_option('#dimension','matrix');snap('matrix')
  page.select_option('#dimension','motionGrid')
  assert page.locator('#groupTable tbody tr').count()>0
  page.select_option('#dimension','frame');page.wait_for_selector('#curve')
  page.click('#bookmark');page.click('[data-tab="saved"]');assert '0931' in page.inner_text('#results')
  page.click('[data-nav="home"].dlogo')
  page.click('[data-open="rider"]')
  page.wait_for_function("document.querySelector('#trace').textContent.includes('683')")
  ready();snap('rider')
  if '--gpt' in sys.argv:
   ask('只看现在这个骑行者，当前帧漏了多少点，具体错成了什么？')
   page.click('[data-do="next"]');ready()
   ask('切帧后呢？跟刚才那帧相比，这次命中多少，是不是已经恢复？')
   ask('请在整个序列 08 找到漏分点最多的三个行人失效事件，打开第一条。')
   snap('conversation')
  else:
   page.click('[data-do="next"]');ready()
   assert '748' in page.inner_text('#trace')
  page.locator('#toolbar [data-nav="report"]').click()
  page.wait_for_selector('#saveHTML:enabled');snap('report')
  with page.expect_download() as download:page.click('#saveHTML')
  assert download.value.path().stat().st_size>4000
  page.click('#exports [data-nav="studio"]')
  page.select_option('#dataset','waymo');page.wait_for_selector('#wayscope')
  assert not page.locator('#workspace').is_visible()
  page.select_option('#dataset','semantickitti');page.wait_for_selector('#workspace:visible');ready()
  page.click('#rangeButton');page.fill('#lo','100');page.fill('#hi','500');page.click('#rangeBox [value=apply]')
  page.wait_for_function("document.querySelector('#meta').textContent.includes('401')&&document.querySelector('#dvframe').textContent.includes('100')")
  ready()
  assert '401' in page.inner_text('#meta')
  page.click('[data-tab="groups"]');page.select_option('#dimension','joint');snap('density')
  page.click('#lang');page.click('[data-do=theme]');snap('dark')
  assert not errors
  print('PASS')
 finally:
  snap('last')
  browser.close()
