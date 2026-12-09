#!/usr/bin/env python3
"""Update one vendored upstream with Git and the recorded local patch."""

import argparse
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib


def git(repo, *args, data=None, env=None):
    return subprocess.run(
        ("git", "-C", repo, *args), input=data, env=env, check=True,
        stdout=subprocess.PIPE,
    ).stdout


def diff(repo, before, after):
    return git(
        repo, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv",
        "--src-prefix=a/", "--dst-prefix=b/", "--no-renames", before, after, "--",
    )


def snapshot(repo, directory, source_tree, manifest_path, manifest, patch_path, patch):
    env = dict(os.environ, GIT_INDEX_FILE=str(repo / ".git" / "vendor-index"))
    git(repo, "read-tree", "--empty", env=env)
    git(repo, "read-tree", f"--prefix={directory}/", source_tree, env=env)
    files = [(manifest_path, manifest)]
    if patch:
        files.append((patch_path, patch))
    for path, content in files:
        blob = git(repo, "hash-object", "-w", "--stdin", data=content).decode().strip()
        git(repo, "update-index", "--add", "--cacheinfo", "100644", blob, path, env=env)
    return git(repo, "write-tree", env=env).decode().strip()


def apply_patch(repo, patch):
    if patch:
        git(repo, "apply", "--index", "--3way", "--whitespace=nowarn", "-", data=patch)


def revision(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("expected a full 40-character Git commit ID")
    return value


def main():
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
    manifests = {
        path.stem: path.relative_to(root)
        for path in (root / "cuda" / "upstreams").glob("*.toml")
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dependency", choices=sorted(manifests))
    parser.add_argument("revision", nargs="?", type=revision)
    parser.add_argument("--check", action="store_true", help="reproduce the current snapshot without updating it")
    parser.add_argument("--resolved-patch", type=Path, help="use this patch for the new revision")
    args = parser.parse_args()
    if args.check:
        if args.revision or args.resolved_patch:
            parser.error("--check takes only a dependency")
    elif not args.revision:
        parser.error("an update requires a commit ID")

    manifest_path = manifests[args.dependency]
    patch_path = manifest_path.with_suffix(".patch")
    manifest = (root / manifest_path).read_bytes()
    source = tomllib.loads(manifest.decode())
    old = revision(source["revision"])
    new = args.revision or old
    directory = source["directory"]
    if git(root, "status", "--porcelain", "--untracked-files=no", "--", directory, manifest_path, patch_path):
        parser.error("commit or restore changes to this dependency before running the updater")
    old_patch = (root / patch_path).read_bytes() if (root / patch_path).exists() else b""
    requested_patch = args.resolved_patch.read_bytes() if args.resolved_patch else old_patch

    scratch = Path(tempfile.mkdtemp(prefix=f"atlas-{args.dependency}-"))
    keep = False
    try:
        git(scratch, "init", "--quiet")
        git(scratch, "config", "core.autocrlf", "false")
        git(scratch, "fetch", "--quiet", "--depth=1", "--no-tags", source["url"], *dict.fromkeys((old, new)))
        git(scratch, "switch", "--quiet", "--detach", old)
        apply_patch(scratch, old_patch)
        old_tree = git(scratch, "write-tree").decode().strip()
        installed = git(root, "rev-parse", f"HEAD:{directory}").decode().strip()
        if old_tree != installed:
            raise RuntimeError("the pinned upstream and patch do not reproduce the committed sources")
        if args.check:
            print(f"{args.dependency}: {old} and its local patch reproduce the committed sources")
            return
        git(scratch, "reset", "--quiet", "--hard", new)
        try:
            apply_patch(scratch, requested_patch)
        except subprocess.CalledProcessError:
            keep = True
            resolved = scratch / "resolved.patch"
            export = shlex.join((
                "git", "-C", str(scratch), "diff", "--cached", "--binary", "--full-index",
                "--src-prefix=a/", "--dst-prefix=b/", "HEAD",
            ))
            retry = shlex.join((
                "python3", "cuda/update-upstream.py", args.dependency, new, "--resolved-patch", str(resolved),
            ))
            print(
                f"Resolve the patch in {scratch} and stage the resolution with Git.\n"
                f"Then run:\n  {export} > {shlex.quote(str(resolved))}\n  {retry}",
                file=sys.stderr,
            )
            raise

        new_tree = git(scratch, "write-tree").decode().strip()
        new_patch = diff(scratch, new, new_tree)
        new_manifest, count = re.subn(
            rb'(?m)^revision = "[0-9a-f]{40}"$', f'revision = "{new}"'.encode(), manifest,
        )
        if count != 1:
            raise RuntimeError("expected one revision entry in the upstream manifest")
        before = snapshot(scratch, directory, old_tree, manifest_path, manifest, patch_path, old_patch)
        after = snapshot(scratch, directory, new_tree, manifest_path, new_manifest, patch_path, new_patch)
        changes = diff(scratch, before, after)
        if changes:
            git(root, "apply", "--index", "--whitespace=nowarn", "-", data=changes)
            print(f"{args.dependency}: staged {old} → {new}")
        else:
            print(f"{args.dependency}: already up to date")
    finally:
        if not keep:
            shutil.rmtree(scratch)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, tomllib.TOMLDecodeError) as error:
        sys.exit(str(error))
