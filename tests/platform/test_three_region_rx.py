# SPDX-License-Identifier: Apache-2.0
"""@file
@brief Compile and run the static-queue CPU/CPU/GPU RX test.

Run the two-region control, then the three-region case in separate processes.
Both send identical packet bytes and require complete CPU/GPU integrity.
"""

import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.fixture(scope="module")
def reproducer(tmp_path_factory):
    """@brief Validate fixture settings and build one executable per test module.

    @return Path to the temporary executable linked against the selected SDK.
    @note No source files, engine implementation or installed SDK are modified.
    """
    required = [
        "DAQIRI_PLATFORM_TX_BDF", "DAQIRI_PLATFORM_RX_BDF",
        "DAQIRI_PLATFORM_TX_MAC", "DAQIRI_PLATFORM_RX_MAC",
        "DAQIRI_PLATFORM_TX_IPV4", "DAQIRI_PLATFORM_RX_IPV4",
    ]
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        message = "Missing cabled GPU fixture settings: " + ", ".join(missing)
        if os.environ.get("DAQIRI_PLATFORM_REQUIRE_THREE_REGION_RX") == "1":
            pytest.fail(message)
        pytest.skip(message)
    source = Path(__file__).with_name("three_region_rx.cpp")
    binary = tmp_path_factory.mktemp("three-region-rx") / "reproducer"
    flags = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "daqiri"], text=True
    )
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-pthread",
               str(source), "-o", str(binary), *shlex.split(flags),
               f"-I{cuda / 'include'}", f"-L{cuda / 'lib64'}", "-lcudart"]
    built = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stdout + built.stderr
    return binary


@pytest.mark.platform
@pytest.mark.parametrize("regions", [2, 3])
def test_three_region_gpu_rx(reproducer, regions):
    """@brief Require successful native three-region RX and exact payload integrity.

    @param reproducer Executable built by the module fixture.
    @param regions Two-region positive control or three-region reproduction.
    """
    result = subprocess.run(
        [str(reproducer), str(regions)], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS: exact CPU/GPU byte integrity" in result.stdout