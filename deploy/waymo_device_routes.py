"""Private-device HTTP endpoints for the public Waymo workbench."""
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from drive_agent_3d.waymo_device import COOKIE, DEVICE_SECONDS, SCAN_PATH, device_view, read_packet, redeem, request_device

PRIVATE = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer"}
LANDING = """<!doctype html><html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>DriveAgent-3D · Waymo</title>
<style>body{font:16px/1.6 system-ui,sans-serif;background:#fafaf8;color:#252929;margin:0}
main{max-width:31rem;margin:10vh auto;padding:1.5rem}label,input,button{display:block}
input,button{font:inherit;padding:.5rem .7rem;border:1px solid #adb2b1;border-radius:4px}
input{box-sizing:border-box;width:100%;margin:.4rem 0 1rem}button{background:#252929;color:white;cursor:pointer}</style>
<main><h2>DriveAgent-3D · Waymo</h2><p id="msg" role="status"></p>
<form hidden id="pair"><label for="url"></label><input id="url" type="password" required autocomplete="off">
<button></button></form></main>
<script>
const en = document.cookie.split("; ").includes("drive_lang=en");
const say = (zh, english) => en ? english : zh;
const form = document.getElementById("pair"), field = document.getElementById("url"), msg = document.getElementById("msg");
const replay = "/?dataset=waymo&waymo_page=replay";
function promptLink(message) {
  msg.textContent = message;
  form.hidden = false;
  field.focus();
}
form.querySelector("label").textContent = say("个人回放链接","Personal replay link");
form.querySelector("button").textContent = say("打开点云回放","Open point cloud replay");
async function pair(code) {
  form.hidden = true;
  msg.textContent = say("正在连接工作站…","Connecting to the workstation…");
  try {
    const response = await fetch("/device/waymo/connect", {method:"POST",body:code,credentials:"same-origin"});
    if (response.ok || (response.status===403 && PAIRED)) { location.replace(replay); return; }
    promptLink(say("链接已使用或过期，请从工作站复制新链接。","This link has expired or was used. Copy a new link from the workstation."));
  } catch { promptLink(say("连接中断，请重试。","Connection interrupted. Try again.")); }
}
form.onsubmit = e => {
  e.preventDefault();
  let url;
  try { url = new URL(field.value.trim()); } catch {}
  if (!url || url.origin !== location.origin || url.pathname !== location.pathname || !/^#[A-Za-z0-9_-]{43}$/.test(url.hash)) {
    promptLink(say("请粘贴工作站生成的完整个人回放链接。","Paste the complete personal link generated on the workstation."));return;
  }
  field.value = "";
  pair(url.hash.slice(1));
};
const code = location.hash.slice(1);
history.replaceState(null,"",location.pathname);
if (code) pair(code);
else if (PAIRED) location.replace(replay);
else promptLink(say("在工作站的 Waymo 页面点「设置 → 在我的其他设备打开」，将链接粘贴到这里。",
                    "In Waymo on the workstation, choose Settings → Open on my other device, then paste the link here."));
</script></html>"""


async def landing(request):
    paired = device_view(request.cookies.get(COOKIE)) is not None
    return HTMLResponse(LANDING.replace("PAIRED", "true" if paired else "false"), headers=PRIVATE)


def same_origin(request):
    from urllib.parse import urlsplit
    try:
        origin = urlsplit(request.headers.get("origin", ""))
        local = origin.scheme == "http" and origin.hostname in ("localhost", "127.0.0.1")
        return (origin.scheme == "https" or local) and origin.netloc == request.headers.get("host")
    except ValueError:
        return False


async def request_access(request):
    if not same_origin(request):
        return Response(status_code=403, headers=PRIVATE)
    result = request_device(request.cookies.get(COOKIE))
    if result is None:
        return Response(status_code=429, headers=PRIVATE)
    token, code, state = result
    response = JSONResponse({"code":code, "state":state}, headers=PRIVATE)
    response.set_cookie(COOKIE, token, max_age=DEVICE_SECONDS, secure=True, httponly=True, samesite="lax")
    return response


async def access_status(request):
    paired = device_view(request.cookies.get(COOKIE)) is not None
    return JSONResponse({"connected":paired}, headers=PRIVATE)


async def connect(request):
    if not same_origin(request):
        return Response(status_code=403, headers=PRIVATE)
    code = bytearray()
    async for chunk in request.stream():
        if len(code) + len(chunk) > 43:
            return Response(status_code=400, headers=PRIVATE)
        code.extend(chunk)
    token = redeem(code.decode("ascii", errors="replace"))
    if not token:
        return Response(status_code=403, headers=PRIVATE)
    response = Response(status_code=204, headers=PRIVATE)
    response.set_cookie(COOKIE, token, max_age=DEVICE_SECONDS, secure=True, httponly=True, samesite="lax")
    return response


async def scan(request):
    if device_view(request.cookies.get(COOKIE)) is None:
        return Response(status_code=403, headers=PRIVATE)
    data = read_packet(request.path_params["key"])
    if data is None:
        return Response(status_code=404, headers=PRIVATE)
    return Response(data, media_type="application/octet-stream", headers=PRIVATE)


routes = [Route("/device/waymo/open", landing), Route("/device/waymo/connect", connect, methods=["POST"]),
          Route("/device/waymo/request", request_access, methods=["POST"]),
          Route("/device/waymo/status", access_status),
          Route(SCAN_PATH + "{key}", scan)]
