"""Rent a Vast.ai GPU for the lab, watch what it costs, destroy it (fork, lab/).
Keys come from the environment, never from files in the repo: VAST_API_KEY, GH_PAT (pushes results to the
lab-results branch of LAB_REPO), and the ones the plan's groups need: HF_TOKEN, SARVAM_API_KEY, CARTESIA_API_KEY,
DEEPGRAM_API_KEY. The machine gets a temporary Vast key of its own (deleted with `destroy`) to destroy itself if
the run outlives LAB_HOURS, so a lost session cannot leave it billing.

usage: python lab/vast.py offers
       python lab/vast.py launch <offer id> [--hours 4] [--branch indic] [--plan plan.json]
       python lab/vast.py status <instance id>
       python lab/vast.py destroy <instance id>"""
import argparse, json, os, sys, time, urllib.parse, urllib.request

API = "https://console.vast.ai/api/v0"
IMAGE = "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04"
PASSED = ("HF_TOKEN", "SARVAM_API_KEY", "CARTESIA_API_KEY", "DEEPGRAM_API_KEY", "ELEVEN_API_KEY")
ONSTART = """#!/bin/bash
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl ca-certificates build-essential python3 python3-dev ffmpeg > /root/apt.log 2>&1
git clone -q -b {branch} https://github.com/{repo}.git /root/oc > /root/clone.log 2>&1
cd /root/oc && setsid nohup python3 lab/orchestrate.py > /root/orchestrate.log 2>&1 &
"""


def call(method, path, body=None, query=None):
    url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['VAST_API_KEY']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode()
    return json.loads(text) if text.strip() else {}


def offers():
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False}, "num_gpus": {"eq": 1},
         "gpu_ram": {"gte": 44000}, "cuda_max_good": {"gte": 13.0}, "disk_space": {"gte": 200}, "inet_down": {"gte": 1000},
         "reliability2": {"gte": 0.98}, "cpu_cores_effective": {"gte": 16}, "dph_total": {"lte": 1.0},
         "gpu_name": {"in": ["A40", "RTX A6000", "L40S", "RTX 6000Ada", "A100 PCIE", "A100 SXM4", "RTX PRO 6000 WS"]},
         "order": [["dph_total", "asc"]], "type": "on-demand", "limit": 20}
    for o in call("GET", "/bundles/", query={"q": json.dumps(q)}).get("offers", []):
        print(f"{o['id']:>9} {o['gpu_name']:<16} {o['gpu_ram'] / 1024:4.0f} GB ${o['dph_total']:.3f}/h "
              f"{o.get('cpu_cores_effective', 0):.0f} cores {o.get('inet_down', 0):.0f} Mb/s cuda {o.get('cuda_max_good')} "
              f"{o.get('geolocation', '?')}")


def temporary_key():
    """a Vast key for the machine alone, so the account's own key never leaves this computer -> (id, key) or (None, None)"""
    try:
        r = call("POST", "/auth/apikeys/", {"name": "open-cascade-lab (temporary)", "permissions": {"api": {
            "instance_read": {}, "instance_write": {}}}})
        return r.get("id"), r.get("key")
    except Exception as e:  # noqa: BLE001
        print(f"no temporary key ({e}); the machine will not be able to destroy itself", file=sys.stderr)
        return None, None


def launch(offer, hours, branch, plan="plan.json"):
    repo = os.environ.get("LAB_REPO", "arvidkarthik2000-hue/open-cascade")
    key_id, key = temporary_key()
    # uv's own Python builds carry the C headers that Triton (vLLM, Maya) compiles against; the image's python3 does not
    env = {"LAB_REPO": repo, "LAB_HOURS": str(hours), "UV_PYTHON_PREFERENCE": "only-managed",
           "LAB_RUN": time.strftime("%Y%m%d-%H%M", time.gmtime()), "LAB_PLAN": plan}
    if os.environ.get("GH_PAT"):  # without it, the results come back through the container log (lab/dump.py)
        env["GH_PAT"] = os.environ["GH_PAT"]
    env.update({k: os.environ[k] for k in PASSED if os.environ.get(k)})
    if key:
        env["VAST_API_KEY"] = key
    body = {"client_id": "me", "image": IMAGE, "disk": 200, "label": "open-cascade-lab", "runtype": "ssh",
            "onstart": ONSTART.format(branch=branch, repo=repo), "env": env}
    r = call("PUT", f"/asks/{offer}/", body)
    print(json.dumps({"instance": r.get("new_contract"), "success": r.get("success"), "temporary_key_id": key_id,
                      "run": env["LAB_RUN"], "keys_passed": [k for k in PASSED if k in env]}))


def status(instance):
    i = call("GET", f"/instances/{instance}/").get("instances") or {}
    started = i.get("start_date") or time.time()
    print(json.dumps({k: i.get(k) for k in ("actual_status", "cur_state", "status_msg", "gpu_name", "dph_total",
                                            "geolocation", "disk_usage")}
                     | {"hours": round((time.time() - started) / 3600, 2),
                        "cost_so_far": round((time.time() - started) / 3600 * (i.get("dph_total") or 0), 3)}))


def destroy(instance, key_id=None):
    print(call("DELETE", f"/instances/{instance}/"))
    if key_id:
        print(call("DELETE", f"/auth/apikeys/{key_id}/"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("offers", "launch", "status", "destroy"))
    p.add_argument("id", nargs="?")
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--branch", default="indic")
    p.add_argument("--plan", default="plan.json", help="launch: the plan in lab/")
    p.add_argument("--key-id", help="destroy: the temporary key to delete too")
    a = p.parse_args()
    if a.action == "offers":
        offers()
    elif a.action == "launch":
        launch(a.id, a.hours, a.branch, a.plan)
    elif a.action == "status":
        status(a.id)
    else:
        destroy(a.id, a.key_id)


if __name__ == "__main__":
    main()
