"""Build a native JRYTune package on the current operating system."""

import importlib.metadata
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tarfile
import zipfile


def run(*args):
    subprocess.run(args, check=True)


def collect_notices(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name in (
        "numpy",
        "sounddevice",
        "praat-parselmouth",
        "cffi",
        "pycparser",
        "pyinstaller",
    ):
        dist = importlib.metadata.distribution(name)
        out = directory / name
        for entry in dist.files or []:
            if (
                "license" in entry.name.lower()
                or "copyright" in entry.name.lower()
                or "licenses" in entry.parts
            ):
                source = dist.locate_file(entry)
                if source.is_file():
                    relative = Path(*entry.parts[1:])
                    if relative.is_absolute() or ".." in relative.parts:
                        continue
                    target = out / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)


def main():
    host = platform.system()
    arch = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(arch, arch)
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--noupx",
        "--name",
        "JRYTune",
        "--hidden-import",
        "parselmouth",
        "JRYTune.py",
    ]
    if host == "Windows":
        args.extend(["--onefile", "--windowed"])
    elif host == "Darwin":
        args.extend(
            [
                "--onedir",
                "--windowed",
                "--osx-bundle-identifier",
                "com.jrycodes.jrytune",
            ]
        )
    else:
        args.append("--onedir")
    run(*args)

    release = Path("packages")
    release.mkdir(exist_ok=True)
    stage = release / "notices"
    collect_notices(stage)
    shutil.copyfile("README.md", stage / "README.md")
    if Path("LICENSE").is_file():
        shutil.copyfile("LICENSE", stage / "LICENSE")
    shutil.copyfile("requirements.txt", stage / "requirements.txt")

    if host == "Windows":
        executable = Path("dist/JRYTune.exe").resolve()
        run(str(executable), "--self-test")
        # Raw exe plus notices package. Keep the GPL notices with redistribution.
        shutil.copyfile(executable, release / "JRYTune-Windows-x64.exe")
        with zipfile.ZipFile(
            release / "JRYTune-Windows-x64.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            archive.write(executable, "JRYTune.exe")
            for file in stage.rglob("*"):
                if file.is_file():
                    archive.write(file, Path("notices") / file.relative_to(stage))
    elif host == "Darwin":
        app = Path("dist/JRYTune.app")
        info_path = app / "Contents/Info.plist"
        with info_path.open("rb") as file:
            info = plistlib.load(file)
        info["NSMicrophoneUsageDescription"] = (
            "JRYTune uses the microphone only when you record vocals."
        )
        with info_path.open("wb") as file:
            plistlib.dump(info, file)
        run("codesign", "--force", "--deep", "--sign", "-", str(app))
        run(str((app / "Contents/MacOS/JRYTune").resolve()), "--self-test")
        mac_stage = release / "mac-stage"
        mac_stage.mkdir(exist_ok=True)
        run("ditto", str(app), str(mac_stage / "JRYTune.app"))
        shutil.copytree(stage, mac_stage / "notices", dirs_exist_ok=True)
        run(
            "ditto",
            "-c",
            "-k",
            "--sequesterRsrc",
            "--keepParent",
            str(mac_stage),
            str(release / f"JRYTune-macOS-{arch}.zip"),
        )
    else:
        bundle = Path("dist/JRYTune")
        run(str((bundle / "JRYTune").resolve()), "--self-test")
        with tarfile.open(release / f"JRYTune-Linux-{arch}.tar.gz", "w:gz") as archive:
            archive.add(bundle, arcname="JRYTune")
            archive.add(stage, arcname="JRYTune/notices")

    for file in release.iterdir():
        if file.is_file():
            print(file.name, file.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
