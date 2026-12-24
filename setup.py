import os
import re
import sys

import setuptools
import torch

try:
    import torch_supa

    PYTORCH_SUPA_INSTALL_PATH = os.path.dirname(os.path.realpath(torch_supa.__file__))
    from torch_supa.utils.cpp_extension import (
        BuildExtension,
        FULLSTACK_HOME,
        SupaExtension,
    )
except ImportError as e:
    import traceback

    print("=" * 80)
    print("Error: Failed to import torch_supa and required dependencies.")
    print("=" * 80)
    print(f"Error Message: {str(e)}")
    print("\nFull Traceback:")
    traceback.print_exc()
    print("=" * 80)
    print("Please install torch_supa first.")
    print("=" * 80)
    sys.exit(1)

SUPA_HOME = FULLSTACK_HOME or os.getenv("BIREN_HOME", "")
if not SUPA_HOME or not os.path.exists(SUPA_HOME):
    print("Error: FULLSTACK_HOME (from torch_supa) or BIREN_HOME must point to the toolchain root")
    sys.exit(1)
print(f"SUPA path: {SUPA_HOME}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_brshmem_host_lib_name(base_dir):
    """Align with open-source get_nvshmem_host_lib_name: resolve host lib soname."""
    from pathlib import Path

    path = Path(base_dir).joinpath("lib")
    for f in path.rglob("libbrshmem_host.so.*"):
        return f.name
    return "libbrshmem_host.so"


def get_torch_version():
    try:
        return re.split(r"^([0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2}).*", torch.__version__)[1]
    except Exception:
        return torch.__version__


# BRSHMEM: strictly align with open-source NVSHMEM logic (setup.py lines 18-55)
disable_brshmem = False
brshmem_dir = os.getenv("BRSHMEM_DIR", None)
brshmem_host_lib = "libbrshmem_host.so"
if brshmem_dir is None:
    print("Error: BRSHMEM_DIR must be set for build")
    sys.exit(1)
else:
    disable_brshmem = not os.path.exists(brshmem_dir)
    if disable_brshmem:
        print(
            "Warning: BRSHMEM_DIR is specified but the directory does not exist. "
            "All internode and low-latency features are disabled\n"
        )

if not disable_brshmem:
    assert os.path.exists(brshmem_dir), f"The specified BRSHMEM directory does not exist: {brshmem_dir}"
    brshmem_host_lib = get_brshmem_host_lib_name(brshmem_dir)

define_macros = []
# Base sources (align with open-source: deep_ep.cpp, runtime, layout, intranode)
# When BRSHMEM enabled: extend with internode, internode_ll (like open-source sources.extend)
enable_log = int(os.getenv('DEEPEP_ENABLE_LOG', 0))
cpp_sources = ["csrc/deep_ep.cpp"]
if enable_log:
    define_macros.append(('DEEPEP_ENABLE_LOG', 1))
    cpp_sources.append("csrc/log.cpp")
su_sources = [
    "csrc/kernels/runtime.su",
    "csrc/kernels/layout.su",
    "csrc/kernels/intranode.su",
]

# -Wno-error: override torch_supa's -Werror; BRSHMEM headers emit warnings that would fail build
cxx_flags = ["-g", "-O2", "-Wno-error", "-Wno-class-memaccess", "-Wno-error=comment", "-Wno-error=attributes"]
brcc_flags = ["-O2", "-fgpu-rdc", "-use-mira=true", "-Wno-error", "-Wno-unused-command-line-argument", "-Wno-error=return-type", "-Wno-error=switch", "-Wno-extern-initializer", "-mllvm", "-disable-licm=1", "-mllvm", "--disable-loop-idiom-memcpy"]
include_dirs = [
    os.path.join(BASE_DIR, "csrc"),
    os.path.join(BASE_DIR, "csrc", "kernels"),
    f"{SUPA_HOME}/supa/include",
]
library_dirs = [f"{SUPA_HOME}/supa/lib", f"{PYTORCH_SUPA_INSTALL_PATH}/lib"]
extra_link_args = []
brcc_dlink_args = ["-fgpu-rdc", "-Wno-error", "-use-mira=true"]

# torch_supa injects --supa-gpu-arch from DEVICE_ARCH into both the brcc compile
# flags and the dlink flags. Must match CMakeLists.txt / .ci/build.sh.
os.environ.setdefault("DEVICE_ARCH", "arch_20,arch_21")
print(f"SUPA architectures (DEVICE_ARCH): {os.environ['DEVICE_ARCH']}")

# Match CMake's case-sensitive `CMAKE_BUILD_TYPE STREQUAL "Debug"` so the two
# build paths stay consistent for any value of DEEPEP_BUILD_TYPE (e.g. "debug"
# is treated as Release here, exactly as CMake would).
build_type = os.getenv('DEEPEP_BUILD_TYPE', 'Release')
debug_build = build_type == 'Debug' or int(os.getenv('DEEPEP_DEBUG', 0))

# Coverage
enable_coverage = int(os.getenv('DEEPEP_ENABLE_COVERAGE', 0))
if enable_coverage:
    cxx_flags.append("--coverage")
    brcc_flags.append("--coverage")
    extra_link_args.append("-lgcov")
    # Locate clang's coverage runtime (provides llvm_gcda_emit_arcs / llvm_gcov_init).
    import glob
    clang_rt = glob.glob(
        os.path.join(SUPA_HOME, "brcc", "lib", "clang", "*", "lib",
                     "x86_64-unknown-linux-gnu", "libclang_rt.profile.a"))
    if clang_rt:
        extra_link_args.append(clang_rt[0])
        print(f"Coverage: linking clang profile runtime: {clang_rt[0]}")
    else:
        print("Coverage WARNING: libclang_rt.profile.a not found under "
              f"{SUPA_HOME}/brcc/lib/clang — link may fail with undefined "
              "llvm_gcda_* symbols")
    print("Coverage instrumentation enabled (DEEPEP_ENABLE_COVERAGE=1)")

# Combine fence.dst
combine_fence_dst = int(os.getenv('DEEPEP_COMBINE_FENCE_DST', '0'))
if combine_fence_dst:
    cxx_flags.append('-DDEEPEP_COMBINE_FENCE_DST')
    brcc_flags.append('-DDEEPEP_COMBINE_FENCE_DST')
    # NUM_PORTS = per-issue fan-out of the carrier atomic-add (cur_dst jumps by
    # NUM_PORTS per sender round; the receiver gate requires cur_dst %
    # NUM_PORTS == 0). NUM_SLOTS stays a runtime kernel arg.
    fence_dst_num_ports = os.getenv('DEEPEP_FENCE_DST_NUM_PORTS', '8')
    cxx_flags.append('-DDEEPEP_FENCE_DST_NUM_PORTS=' + fence_dst_num_ports)
    brcc_flags.append('-DDEEPEP_FENCE_DST_NUM_PORTS=' + fence_dst_num_ports)
    print("Combine kernel: fence.dst release optimization enabled "
          "(DEEPEP_COMBINE_FENCE_DST=1, NUM_PORTS=" + fence_dst_num_ports +
          ", runtime NUM_SLOTS, carrier=fence_remote)")

# Dispatch fence.dst
dispatch_fence_dst = int(os.getenv('DEEPEP_DISPATCH_FENCE_DST', '0'))
if dispatch_fence_dst:
    cxx_flags.append('-DDEEPEP_DISPATCH_FENCE_DST')
    brcc_flags.append('-DDEEPEP_DISPATCH_FENCE_DST')
    # NUM_PORTS: see the combine block above; NUM_SLOTS stays a runtime kernel
    # arg (no compile-time macro).
    fence_dst_num_ports = os.getenv('DEEPEP_FENCE_DST_NUM_PORTS', '8')
    cxx_flags.append('-DDEEPEP_FENCE_DST_NUM_PORTS=' + fence_dst_num_ports)
    brcc_flags.append('-DDEEPEP_FENCE_DST_NUM_PORTS=' + fence_dst_num_ports)
    print("Dispatch kernel: fence.dst release optimization enabled "
          "(DEEPEP_DISPATCH_FENCE_DST=1, NUM_PORTS=" + fence_dst_num_ports +
          ", runtime NUM_SLOTS, carrier=fence_remote)")

print("Using MIRA code path")
if debug_build:
    # -DNDEBUG
    brcc_flags.extend(['-gsupa', '-fsupa-device-opt', '-DNDEBUG'])
    brcc_dlink_args.extend(['-gsupa', '-fsupa-device-opt'])
    print("  MIRA + Debug (DEEPEP_BUILD_TYPE=Debug): added -gsupa -fsupa-device-opt -DNDEBUG to brcc/dlink (device line info for brdisasm)")

disable_sm90_features = int(os.getenv('DISABLE_SM90_FEATURES', 0))
if disable_sm90_features:
    cxx_flags.append('-DDISABLE_SM90_FEATURES')
    brcc_flags.append('-DDISABLE_SM90_FEATURES')
    assert disable_brshmem, "DISABLE_SM90_FEATURES requires BRSHMEM to be disabled"

# BRSHMEM flags (align with open-source NVSHMEM: if disable add compile macro only; else extend sources, includes, libs, link)
if disable_brshmem:
    cxx_flags.append("-DDISABLE_BRSHMEM")
    brcc_flags.append("-DDISABLE_BRSHMEM")
else:
    su_sources.extend(["csrc/kernels/internode.su", "csrc/kernels/internode_ll.su"])
    include_dirs.extend([f"{brshmem_dir}/include", f"{brshmem_dir}/include/non_abi"])
    library_dirs.extend([f"{brshmem_dir}/lib"])
    extra_link_args.extend([
        f"-l:{brshmem_host_lib}",
        "-l:libbrshmem_device.a",
        f"-Wl,-rpath,{brshmem_dir}/lib",
    ])
    # brcc device link (align with open-source nvcc_dlink): -dlink -L -lnvshmem_device
    # torch_supa uses --supa-device-only -> dlink.o linked into main .so, single output
    brcc_dlink_args.extend([
        f"-L{brshmem_dir}/lib",
        os.path.join(brshmem_dir, "lib", "libbrshmem_device.a"),
        #f"-l:{brshmem_host_lib}",
    ])

all_sources = cpp_sources + su_sources

deep_ep_ext = SupaExtension(
    name="deep_ep_cpp",
    sources=all_sources,
    include_dirs=include_dirs,
    library_dirs=library_dirs,
    define_macros=define_macros,
    extra_link_args=extra_link_args,
    libraries=["torch_supa"],
    extra_compile_args={
        "cxx": cxx_flags,
        "brcc": brcc_flags,
        "brcc_dlink": brcc_dlink_args,
    },
)

ext_modules = [deep_ep_ext]


if __name__ == "__main__":
    print("Build summary:")
    print(f" > Sources: {all_sources}")
    print(f" > Includes: {include_dirs}")
    print(f" > Libraries: {library_dirs}")
    print(f" > Link flags: {extra_link_args}")
    print(f" > BRSHMEM path: {brshmem_dir}")
    print()

    deep_ep_version = "2.0.0.dev1" # BR2XX version

    version_content = (
        "# Autogenerated by setup.py at build time — do not edit, do not commit (.gitignore'd).\n"
        "#\n"
        "# Purpose: records the torch ABI this deep_ep wheel was built against, e.g.\n"
        "#   2.0.0.20900+br2xx -> torch 2.9.0 (major*10000 + minor*100 + patch = 20900)\n"
        "# deep_ep/__init__.py reads __version__ at import time and compares the 4th\n"
        "# numeric component against the installed torch_supa's embedded ABI; a mismatch\n"
        "# (undefined symbols / segfault risk) raises a clear ImportError instead of\n"
        "# failing silently. Without this file the installed wheel would not know which\n"
        "# ABI matrix slot (20600/20800/.../21200) it belongs to.\n"
        "#\n"
        "# setup.py rewrites this file on every build, so each matrix wheel ships its own\n"
        "# correct value. It is generated before packaging and shipped inside the wheel.\n"
        f"__version__ = '{deep_ep_version}'\n"
    )
    version_py = os.path.join(BASE_DIR, "deep_ep", "version.py")
    exist_content = None
    if os.path.exists(version_py):
        with open(version_py, "r") as f:
            exist_content = f.read()
    if exist_content != version_content:
        with open(version_py, "w") as f:
            f.write(version_content)

    supa_version = torch_supa.__version__
    install_requires = [f"torch_supa=={supa_version}"]

    # Build-time sanity: torch_supa's embedded torch ABI must match the torch
    # this build compiles against, otherwise the wheel itself is inconsistent.
    torch_versions = [int(v) for v in get_torch_version().split(".")]
    torch_version_num = torch_versions[0] * 10000 + torch_versions[1] * 100 + torch_versions[2]
    m = re.search(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", supa_version)
    if m and int(m.group(4)) != torch_version_num:
        print("Error: torch_supa / torch ABI mismatch in build env")
        print(f" > torch in this env: {get_torch_version()} (ABI {torch_version_num})")
        print(f" > torch_supa installed: {supa_version} (ABI {m.group(4)})")
        print(" > Install the torch_supa matching this env's torch, then rebuild")
        sys.exit(1)
    print(f" > Required torch_supa: {install_requires[0]}")

    setuptools.setup(
        name="deep_ep",
        version=deep_ep_version,
        packages=setuptools.find_packages(include=["deep_ep"]),
        install_requires=install_requires,
        ext_modules=ext_modules,
        cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    )
