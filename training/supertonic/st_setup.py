"""Step 1: pull repos + weights into a Modal volume and inspect them.

Run:  modal run st_setup.py
"""
import modal

app = modal.App("supertonic-ar-setup")
vol = modal.Volume.from_name("supertonic-ar", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs")
    .pip_install("huggingface_hub[hf_transfer]==0.36.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

V = "/vol"
REPOS = {
    "supertonic": "https://github.com/supertone-oss-archive/supertonic",
    "yentur-v3-pytorch": "https://github.com/yentur/supertonic-v3-pytorch",
    "masab009-training": "https://github.com/masab009/SuperTonic-TTS-training",
    "blue-codec": "https://github.com/maxmelichov/blue-codec",
    "ori-training": "https://github.com/ORI-Muchim/supertonictts-training",
}
HF = {
    "supertonic-3": ("supertone-oss-archive/supertonic-3", "aafc6e32416a594460b32413efc49d7fe4ce6d46"),
    "omeryentur-v3-pt": ("omeryentur/supertonic", None),
    "blue-codec": ("notmax123/blue-codec", None),
}


@app.function(image=image, volumes={V: vol}, timeout=1800)
def setup():
    import json
    import os
    import subprocess
    from huggingface_hub import snapshot_download

    os.makedirs(f"{V}/repos", exist_ok=True)
    os.makedirs(f"{V}/hf", exist_ok=True)
    for name, url in REPOS.items():
        dst = f"{V}/repos/{name}"
        if os.path.exists(dst):
            print(f"[repo] {name}: exists")
            continue
        r = subprocess.run(["git", "clone", "--depth", "1", url, dst], capture_output=True, text=True)
        print(f"[repo] {name}: rc={r.returncode} {r.stderr.strip()[-300:]}")
        if r.returncode == 0:
            sha = subprocess.run(["git", "-C", dst, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            print(f"        HEAD={sha}")

    for name, (repo, rev) in HF.items():
        dst = f"{V}/hf/{name}"
        try:
            snapshot_download(repo, revision=rev, local_dir=dst)
            print(f"[hf] {name}: ok")
        except Exception as e:  # noqa: BLE001
            print(f"[hf] {name}: FAILED {type(e).__name__}: {str(e)[:300]}")
    vol.commit()

    # ---- inspection ----
    def tree(root, maxdepth=3):
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in (".git", "node_modules")]
            depth = dp[len(root):].count(os.sep)
            if depth >= maxdepth:
                dn[:] = []
            for f in sorted(fn):
                p = os.path.join(dp, f)
                print(f"   {os.path.relpath(p, root)}  ({os.path.getsize(p)/1e6:.2f} MB)")

    for name in HF:
        print(f"\n===== HF {name}")
        if os.path.exists(f"{V}/hf/{name}"):
            tree(f"{V}/hf/{name}")
    for name in ["yentur-v3-pytorch", "masab009-training", "blue-codec"]:
        print(f"\n===== REPO {name}")
        if os.path.exists(f"{V}/repos/{name}"):
            tree(f"{V}/repos/{name}", maxdepth=2)

    onnx = f"{V}/hf/supertonic-3/onnx"
    if os.path.exists(f"{onnx}/tts.json"):
        print("\n===== tts.json")
        print(open(f"{onnx}/tts.json").read()[:4000])
    idx_path = f"{onnx}/unicode_indexer.json"
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        print(f"\n===== unicode_indexer: type={type(idx).__name__} len={len(idx)}")
        if isinstance(idx, list):
            valid = {i for i, v in enumerate(idx) if v is not None and v != -1}
        else:
            valid = {int(k) for k in idx}
        ar_letters = list(range(0x0621, 0x063B)) + list(range(0x0641, 0x064B))
        harakat = list(range(0x064B, 0x0653))  # fathatan..sukun
        extra = [0x0670, 0x0640, 0x060C, 0x061B, 0x061F, 0x0660, 0x0669, 0x066A, 0x066B, 0x066C]
        for label, cps in [("letters", ar_letters), ("harakat", harakat), ("extra", extra)]:
            missing = [f"U+{c:04X}({chr(c)})" for c in cps if c not in valid]
            print(f"  {label}: {len(cps)-len(missing)}/{len(cps)} present; missing={missing}")
        print(f"  max codepoint covered: U+{max(valid):04X}; vocab ids: {len(valid)}")
    for vs in sorted(os.listdir(f"{V}/hf/supertonic-3/voice_styles")) if os.path.exists(f"{V}/hf/supertonic-3/voice_styles") else []:
        print("  voice:", vs)
