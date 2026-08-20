"""souffle_engine.py -- CAP-2: Souffle-compiled path with an explicit,
off-query-path recompute step.

`recompute()` is the ONLY place this module invokes the Souffle CLI. It is
meant to be called on fact-change events (a new/changed owns or member_of
edge), never per query. Once it has run, `load_grants()` materializes the
resulting transitive closure (grant.csv) into a plain dict, and `query()` is
just an O(1) dict lookup against that dict -- there is no proof search left to
do at query time, which is the entire point of the compiled path (Diagram 2 in
architecture-diagrams.md).

Souffle has no apt/snap/conda package in this sandbox. `find_souffle_binary()`
checks PATH first, then falls back to a locally vendored copy under
`.tools/souffle/` (gitignored), downloaded from the official GitHub release
and extracted without root via `dpkg-deb -x` on first use.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import stat
import subprocess
import time
import urllib.error
import urllib.request
from typing import Dict, Optional, Set

_HERE = os.path.dirname(os.path.abspath(__file__))
_RULES_PATH = os.path.join(_HERE, "souffle_rules.dl")
_TOOLS_DIR = os.path.join(_HERE, ".tools")
_VENDOR_PREFIX = os.path.join(_TOOLS_DIR, "souffle")
_VENDOR_DEB_URL = (
    "https://github.com/souffle-lang/souffle/releases/download/2.5/"
    "x86_64-ubuntu-2404-souffle-2.5-Linux.deb"
)
# Pinned alongside the URL above (from the release's own sha512sum.txt) so a
# swapped or corrupted download is caught before we extract and execute it.
_VENDOR_DEB_SHA512 = (
    "6b86e554f6aa5abf8a8b55d8312ae37c0957c5bd6c9edeea89246db9406f645"
    "ec5e600b84fe6636b1c163da556f0da6c3d2dad46c1083413f2fcf4f95b9ac62c"
)
_VENDOR_DOWNLOAD_TIMEOUT_SECONDS = 30


def find_souffle_binary() -> str:
    """Locate a usable `souffle` binary: PATH first, then a locally vendored
    copy under `.tools/souffle/`, downloading + extracting it without root
    (via `dpkg-deb -x`) against the official GitHub release asset if neither
    is present yet.
    """
    on_path = shutil.which("souffle")
    if on_path:
        return on_path

    vendored = os.path.join(_VENDOR_PREFIX, "usr", "bin", "souffle")
    if os.path.isfile(vendored) and os.access(vendored, os.X_OK):
        return vendored

    return _vendor_souffle()


def _vendor_souffle() -> str:
    # The vendored asset is a fixed x86_64 Ubuntu 24.04 .deb. On any other
    # architecture it would download "successfully" and only fail later, with
    # a confusing exec-format/glibc error, when we actually try to run it.
    machine = platform.machine().lower()
    if machine not in ("x86_64", "amd64"):
        raise RuntimeError(
            f"No vendored souffle build available for this architecture "
            f"({machine!r}). Install souffle manually (e.g. `apt install "
            f"souffle`, or build from source) -- see README.md."
        )

    os.makedirs(_TOOLS_DIR, exist_ok=True)
    deb_path = os.path.join(_TOOLS_DIR, "souffle.deb")
    print(f"[souffle_engine] souffle not found on PATH; downloading {_VENDOR_DEB_URL} ...")
    try:
        # urlretrieve() has no timeout param; use urlopen() so a stalled
        # connection fails after _VENDOR_DOWNLOAD_TIMEOUT_SECONDS instead of
        # hanging the whole script indefinitely.
        with urllib.request.urlopen(
            _VENDOR_DEB_URL, timeout=_VENDOR_DOWNLOAD_TIMEOUT_SECONDS
        ) as response, open(deb_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Could not download the vendored souffle release from "
            f"{_VENDOR_DEB_URL}: {exc}. Install souffle manually (e.g. `apt "
            f"install souffle`) -- see README.md."
        ) from exc

    digest = hashlib.sha512()
    with open(deb_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != _VENDOR_DEB_SHA512:
        os.remove(deb_path)
        raise RuntimeError(
            f"Downloaded souffle .deb at {_VENDOR_DEB_URL} does not match the "
            f"pinned sha512 checksum -- refusing to extract/execute a "
            f"possibly-corrupted or tampered binary."
        )

    if shutil.which("dpkg-deb") is None:
        raise RuntimeError(
            "dpkg-deb is required to extract the vendored souffle .deb without "
            "root, but was not found on PATH. Either install souffle via your "
            "package manager (e.g. `apt install souffle`) or make dpkg-deb "
            "available."
        )

    try:
        subprocess.run(
            ["dpkg-deb", "-x", deb_path, _VENDOR_PREFIX], check=True, capture_output=True, text=True
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"dpkg-deb failed to extract {deb_path}: {exc.stderr}"
        ) from exc

    vendored = os.path.join(_VENDOR_PREFIX, "usr", "bin", "souffle")
    if not os.path.isfile(vendored):
        raise RuntimeError(f"souffle binary not found after extraction at {vendored}")
    mode = os.stat(vendored).st_mode
    os.chmod(vendored, mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[souffle_engine] vendored souffle ready at {vendored}")
    return vendored


def recompute(facts_dir: str, output_dir: str, souffle_bin: Optional[str] = None) -> float:
    """Explicit, off-query-path batch recompute of the transitive closure.

    Invokes `souffle -F facts_dir -D output_dir souffle_rules.dl`, which reads
    member_of.facts / owns.facts from `facts_dir` and writes the materialized
    `grant` relation to `output_dir/grant.csv`. Returns the wall-clock seconds
    spent -- callers should report this as a one-time cost, separate from
    per-query lookup cost. This function must NEVER be called on the query
    path (that's what makes it "incremental" in this demo's deliberately
    simplified sense -- see README.md).
    """
    binary = souffle_bin or find_souffle_binary()
    os.makedirs(output_dir, exist_ok=True)
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [binary, "-F", facts_dir, "-D", output_dir, _RULES_PATH],
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Could not execute souffle binary at {binary!r}: {exc}. It may be "
            f"stale, non-executable, or built for a different architecture -- "
            f"delete `.tools/souffle/` to force re-vendoring, or install "
            f"souffle manually (see README.md)."
        ) from exc
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(
            f"souffle exited with code {proc.returncode}\nstdout: {proc.stdout}\n"
            f"stderr: {proc.stderr}"
        )
    return elapsed


def load_grants(output_dir: str) -> Dict[str, Set[str]]:
    """Materialize grant.csv into a dict for O(1) per-query lookup.

    This is the "read the already-computed closure" step from Diagram 2:
    build it once after recompute(), then reuse it for every query.
    """
    grants: Dict[str, Set[str]] = {}
    path = os.path.join(output_dir, "grant.csv")
    if not os.path.isfile(path):
        return grants
    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(
                    f"{path}:{lineno}: expected 2 tab-separated fields, got "
                    f"{len(parts)}: {line!r}"
                )
            a, b = parts
            grants.setdefault(a, set()).add(b)
    return grants


def query(grants: Dict[str, Set[str]], user: str, doc: str) -> bool:
    """O(1) post-recompute lookup -- the entire query-path cost of CAP-2."""
    return doc in grants.get(user, ())


def _run_demo(n_chain: int) -> None:
    import sys
    import tempfile

    from kg_store import build_and_export
    from seed_data import generate_seed_data

    seed = generate_seed_data(n_chain)
    workdir = tempfile.mkdtemp(prefix="pebblo-derivation-souffle-")
    facts_dir = os.path.join(workdir, "facts")
    output_dir = os.path.join(workdir, "output")
    store = build_and_export(seed, os.path.join(workdir, "facts.pl"), facts_dir)
    store.close()

    print(f"CAP-2: Souffle compiled reasoner  (n_chain={n_chain}, "
          f"fact-base size={seed.fact_count})")

    binary = find_souffle_binary()
    print(f"Using souffle binary: {binary}")

    recompute_seconds = recompute(facts_dir, output_dir, souffle_bin=binary)
    print(f"recompute() [one-time, off the query path]: {recompute_seconds * 1000:.3f} ms\n")

    grants = load_grants(output_dir)

    all_ok = True
    for case in seed.core_cases:
        start = time.perf_counter()
        result = query(grants, case.user, case.doc)
        elapsed = time.perf_counter() - start
        verdict = "GRANT" if result else "DENY"
        expected = "GRANT" if case.expected_grant else "DENY"
        ok = result == case.expected_grant
        all_ok = all_ok and ok
        status = "OK" if ok else "MISMATCH"
        print(
            f"  [{status}] grant({case.user}, {case.doc}) = {verdict} "
            f"(expected {expected}, {elapsed * 1000:.5f} ms post-recompute lookup) "
            f"-- {case.description}"
        )

    print()
    if all_ok:
        print("All core access-check scenarios matched expectations.")
    else:
        print("Some scenarios did NOT match expectations -- see MISMATCH lines above.")
        sys.exit(1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-chain", type=int, default=10, help="Chain length for the demo")
    args = parser.parse_args()
    _run_demo(args.n_chain)
