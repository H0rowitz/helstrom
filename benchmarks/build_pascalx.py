"""Build the optional PascalX benchmark library outside the Python package."""

import hashlib
import os
import shlex
import subprocess
from pathlib import Path
from urllib.request import urlopen

REVISION = "79ecec69cfc119dca2a4f19c3c43ae0fef57767b"
SOURCES = {
    "davies.cpp": "54c8bf654dc61bcba5f31c5d1ed865fba3cb172bd75858a6419ab9fb29de2be1",
    "davies.hpp": "04defa8d5f26ad50a8270764bce553786aa69447a3da5d77c24058f246ede8bd",
    "ruben.cpp": "0d447f1194721fecc904ca859abb2520e2801922d9d881109fc5160c82849cdb",
}
BUILD = Path(__file__).resolve().parents[1] / "build" / "pascalx_native"
LIBRARY = BUILD / "pascalx.so"


def prepare(name: str, digest: str) -> None:
    url = f"https://raw.githubusercontent.com/BergmannLab/PascalX/{REVISION}/core/{name}"
    with urlopen(url, timeout=30) as response:
        source = response.read()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Unexpected contents for {url}")

    # The unused quadmath overloads cannot compile on Apple Silicon.
    code = source.decode().replace("#include <boost/multiprecision/float128.hpp>", "")
    code = code.replace("float128", "cpp_bin_float_quad")
    # All allocations released by delete in these pinned sources use new[].
    code = code.replace("delete(", "delete[](")
    for symbol in ("onemin_davies", "onemin_ruben", "onemin_ruben_128b", "onemin_ruben_100d"):
        code = code.replace(f"double {symbol}(", f'extern "C" double {symbol}(')
    (BUILD / name).write_text(code)


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    for name, digest in SOURCES.items():
        prepare(name, digest)
    flags = shlex.split(os.environ.get("CPPFLAGS", "")) + shlex.split(
        os.environ.get("CXXFLAGS", "")
    )
    for prefix in (os.environ.get("BOOST_ROOT"), "/opt/homebrew", "/usr/local"):
        if not prefix:
            continue
        header_dir = Path(prefix).resolve() / "include"
        if (header_dir / "boost/version.hpp").exists():
            flags.append(f"-I{header_dir}")
            break
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            *flags,
            "-fPIC",
            "-shared",
            "davies.cpp",
            "ruben.cpp",
            "-o",
            str(LIBRARY),
        ],
        cwd=BUILD,
        check=True,
    )
    print(LIBRARY)


if __name__ == "__main__":
    main()
