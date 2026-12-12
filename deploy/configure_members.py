"""Set the Google sign-in allowlist and start the project HTTPS endpoint."""
from getpass import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import ProxyHandler, build_opener

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / ".runtime/ngrok"
UNIT = PROJECT / "deploy/systemd/driveagent-members.service"


def save(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f)
    os.replace(f.name, path)


def policy_for(emails):
    if not emails or not all(re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", e) for e in emails):
        raise ValueError("请输入完整的 Google 账号邮箱，多个邮箱用逗号分隔。")
    return {"on_http_request": [
        {"actions": [{"type": "oauth", "config": {"provider": "google"}}]},
        {"expressions": [f"!(actions.ngrok.oauth.identity.email in {json.dumps(emails)})"],
         "actions": [{"type": "deny", "config": {"status_code": 403}}]}
    ]}


def main():
    if not sys.stdin.isatty():
        sys.exit("请在本机终端运行，以便隐藏输入令牌。")
    binary = RUNTIME / "ngrok"
    if not binary.is_file():
        sys.exit(f"缺少客户端 {binary}")
    raw = input("允许登录的 Google 邮箱（含你自己，多个用逗号分隔）：")
    policy = policy_for(sorted({s.strip().lower() for s in raw.replace("，", ",").split(",") if s.strip()}))
    cfg = RUNTIME / "agent.yml"
    if not cfg.exists() or input("更换已保存的 ngrok Authtoken？[y/N] ").lower() == "y":
        token = getpass("粘贴 ngrok Authtoken 后按回车（输入隐藏）：").strip()
        if not token or any(c.isspace() for c in token):
            sys.exit("令牌为空或格式有误。")
        save(cfg, {"version": "3", "agent": {"authtoken": token, "web_addr": "127.0.0.1:4851"}})
    subprocess.run([binary, "config", "check", "--config", cfg], check=True)
    save(RUNTIME / "members.json", policy)
    public_unit = "driveagent-public.service"
    if subprocess.run(["systemctl", "--user", "is-enabled", "--quiet", public_unit]).returncode == 0:
        subprocess.run(["systemctl", "--user", "disable", "--now", public_unit], check=True)
    subprocess.run(["systemctl", "--user", "enable", str(UNIT)], check=True)
    subprocess.run(["systemctl", "--user", "restart", UNIT.name], check=True)
    opener = build_opener(ProxyHandler({}))
    for _ in range(25):
        try:
            with opener.open("http://127.0.0.1:4851/api/tunnels", timeout=2) as r:
                for t in json.load(r).get("tunnels", []):
                    url = t.get("public_url", "")
                    if url.startswith("https://"):
                        print("成员登录地址", url)
                        return
        except (OSError, ValueError):
            pass
        sleep(1)
    sys.exit("尚未取得成员登录地址。可在本机查看 journalctl --user -u driveagent-members -n 15")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
