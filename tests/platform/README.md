# Platform tests

This directory is reserved for correctness and qualification tests that require a
provisioned GPU, NIC, privileged container, hugepages, or specific host topology. Keep
test logic capability-oriented; dedicated CI/CD jobs select it according to each
runner's declared platform profile. See the parent [testing guide](../README.md) for
the marker, preflight, and local-reproduction policy.

## Named-endpoint raw ibverbs test

`test_named_endpoints.py` materializes the checked-in
`examples/daqiri_example_named_endpoints_tx_rx.yaml` template for one mlx5 device,
initializes the ibverbs engine, creates the runtime endpoint, and requires the example
to report at least one named-endpoint TX packet and a successful NIC completion drain. It
preserves the template's published memory and batch sizing so the test also covers the
example's device-capacity requirements. Set:

- `DAQIRI_PLATFORM_IBVERBS_BDF` to the mlx5 PCI BDF (for example `0000:01:00.0`).
- `DAQIRI_NAMED_ENDPOINTS_EXAMPLE` when the executable is not at
  `build/examples/daqiri_example_named_endpoints`.
- `DAQIRI_PLATFORM_CPU_CORES` optionally to five comma-separated allowed CPU IDs;
  otherwise the test selects the first five CPUs in its affinity mask.
- `DAQIRI_PLATFORM_REQUIRE_NAMED_ENDPOINTS=1` in the dedicated qualification job so
  missing capabilities fail preflight instead of producing a local-development skip.

Run the focused test in the privileged GPU/NIC container with:

```bash
docker run --rm --privileged --gpus all --network host \
  -v /dev/hugepages:/dev/hugepages \
  -v "$PWD:/workspace/daqiri:ro" -w /workspace/daqiri \
  -e DAQIRI_PLATFORM_IBVERBS_BDF=0000:01:00.0 \
  -e DAQIRI_PLATFORM_REQUIRE_NAMED_ENDPOINTS=1 \
  <daqiri-test-image> \
python3 -m pytest tests/platform/test_named_endpoints.py \
  -m platform -p no:cacheprovider
```

Host networking exposes the mlx5 netdev used to discover the endpoint source MAC.

## Three-region GPU RX reproducer

Our goal is to receive `[HEADERS][RTPS][GPU Payload]` in three separate memory
regions: network headers and RTPS bytes in CPU memory, payload in GPU memory.
The reproducer uses DAQIRI's native raw ibverbs API and static queues, sending
one packet between two cabled NIC ports. The RTPS span contains a test pattern.

```text
Packet byte offsets:
0              42                  1042                       5142
| HEADERS      | RTPS                | GPU Payload              |
| 42 bytes     | 1000 bytes          | 4100 bytes               |

RX destinations (separate allocations):
   segment 0          segment 1             segment 2
  +-------------+    +----------------+    +---------------------+
  | HEADERS     |    | RTPS           |    | GPU Payload         |
  | CPU region  |    | CPU region     |    | GPU region          |
  +-------------+    +----------------+    +---------------------+
```

`test_three_region_rx.py` runs `three_region_rx.cpp` with this layout and a
two-region control that combines HEADERS and RTPS into one CPU region.

**The three-region case does not work with the tested ibverbs backend.** On
IGX / RTX 6000 Ada / ConnectX-7, Release DAQIRI `eef86c5`, RX reports three
segments, but `pkts[2]` and `pkt_lens[2]` are null. The test fails before calling
the third-segment getters. The two-region control passes CPU/GPU byte checks.

The identified backend gaps are: burst metadata allocation initializes only
segments 0/1; RX completion publishes split packets only for the two-segment
case; three-region scatter uses padded slot sizes instead of the intended
region lengths. The engine is unchanged in this reproducer.
export DAQIRI_PLATFORM_RX_MAC=3c:6d:66:11:91:56

