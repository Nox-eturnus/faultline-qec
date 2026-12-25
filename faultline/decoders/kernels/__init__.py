"""Build and locate the C++ kernels.

    python -m faultline.decoders.kernels [compiler]

compiles decoders.cpp (bit-level union-find and six-bit min-sum BP+OSD), union_find_timed.cpp
(union-find with a flip at a chosen growth step) and bicycle_bp.cpp (two-layer bicycle checks)
against the bundled LDPC 2.4.1 headers (MIT licence). The published results used MinGW-w64
GCC 8.1.0 with the flags below. Set FAULTLINE_KERNELS to use libraries built elsewhere.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUFFIX = ".dll" if sys.platform == "win32" else ".so"
NAMES = ("decoders", "bicycle_bp", "union_find_timed")


def library(name):
    return (Path(os.environ.get("FAULTLINE_KERNELS", HERE)) / (name + SUFFIX)).resolve()


def build(compiler="g++"):
    flags = ["-O3", "-std=c++17", "-shared"] + (["-static"] if sys.platform == "win32" else ["-fPIC"])
    for name in NAMES:
        cmd = [compiler, *flags, "-I", str(HERE/"third_party"/"ldpc"), str(HERE/(name+".cpp")),
               "-o", str(library(name))]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    build(*sys.argv[1:])
