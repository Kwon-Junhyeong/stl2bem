"""Build the optional C++ boundary matrix extension."""

import os
import sys

from setuptools import Extension, __version__, setup

if int(__version__.split(".")[0]) < 77:
    raise RuntimeError("Building stl2bem requires setuptools 77 or newer. "
                       "Upgrade pip and setuptools in the build environment.")


def band_extension():
    if sys.implementation.name != "cpython":
        raise RuntimeError("The C++ band extension requires CPython.")
    if sys.platform == "win32":
        compile_args = ["/std:c++17", "/O2", "/EHsc", "/fp:precise"]
        link_args = []
    else:
        compile_args = [
            "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-fvisibility=hidden", "-pthread",
        ]
        link_args = ["-pthread"]
    return Extension(
        "stl2bem._native_band",
        sources=["native/bindings.cpp"],
        depends=["native/geometry.hpp", "native/band.hpp", "native/lanes.hpp"],
        language="c++",
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


build_band = os.environ.get("STL2BEM_BUILD_BAND", "0")
if build_band not in ("0", "1"):
    raise RuntimeError("Set STL2BEM_BUILD_BAND to 1 to compile the band extension or 0 to skip it.")
setup(ext_modules=[band_extension()] if build_band == "1" else [])
