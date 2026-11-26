"""Install a checksum-verified Blender locally on Apple Silicon macOS."""
import hashlib
import platform
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VERSION = "4.5.15"
BASE = "https://download.blender.org/release/Blender4.5/"


def main():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("Install Blender 4.5 LTS and set BLENDER_BIN on this platform.")
    target = ROOT / ".tools" / "Blender.app"
    executable = target / "Contents/MacOS/Blender"
    if executable.exists():
        subprocess.run([str(executable), "--version"], check=True)
        return
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    name = f"blender-{VERSION}-macos-arm64.dmg"
    dmg = cache / name
    with urllib.request.urlopen(BASE + f"blender-{VERSION}.sha256", timeout=60) as response:
        checksums = response.read().decode()
    matches = [line.split()[0] for line in checksums.splitlines() if line.split()[-1].lstrip("*") == name]
    if len(matches) != 1:
        raise SystemExit("Could not identify the official SHA-256 checksum.")
    if not dmg.exists():
        partial = dmg.with_suffix(".download")
        print(f"Downloading Blender {VERSION} (~298 MiB)", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "2", "--connect-timeout", "30", "--max-time", "900", "--output", str(partial), BASE + name], check=True)
        partial.replace(dmg)
    digest = hashlib.sha256()
    with dmg.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != matches[0]:
        raise SystemExit("Blender checksum mismatch. Remove the cached DMG before retrying.")
    print("Official SHA-256 verified.", flush=True)
    mount = cache / "blender-mount"
    mount.mkdir(exist_ok=True)
    subprocess.run(["hdiutil", "attach", str(dmg), "-nobrowse", "-readonly", "-mountpoint", str(mount)], check=True)
    try:
        target.parent.mkdir(exist_ok=True)
        shutil.copytree(mount / "Blender.app", target, symlinks=True)
    finally:
        subprocess.run(["hdiutil", "detach", str(mount)], check=True)
    subprocess.run([str(executable), "--version"], check=True)


if __name__ == "__main__":
    main()
