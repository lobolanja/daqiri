// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receives one packet in two CPU regions and a third GPU region.
 *
 * @par Preconditions
 * Run inside a privileged GPU container with hugepages and two physically
 * cabled mlx5 ports. Environment variables identify PCI functions, MAC/IPv4
 * addresses, GPU, NUMA node and allowed CPU cores. Use an installed DAQIRI SDK
 * built from the revision under investigation.
 *
 * @par Test sequence
 * 1. Configure static regions, worker TX/RX queues and UDP steering before init.
 *    TX: CPU(1042)/GPU(4100). RX: CPU(42)/CPU(1000)/GPU(4100), 256 slots.
 *    The two-region control combines the RX CPU regions into CPU(1042).
 * 2. Initialize DAQIRI and acquire one TX packet.
 * 3. Fill CPU/GPU patterns, build Ethernet/IPv4/UDP headers and transmit once.
 * 4. Wait up to five seconds for RX and check all metadata arrays before getters.
 * 5. Check exact segment lengths, CPU bytes, GPU residence and GPU bytes.
 * 6. Release bursts, then shut down DAQIRI, including on validation failure.
 */
#include <daqiri/daqiri.h>
#include <cuda_runtime_api.h>
#include <arpa/inet.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
/** @brief Configured wire spans and packet-slot count, not padded allocation strides. */
constexpr int kNetwork = 42, kCpu = 1000, kGpu = 4100, kSlots = 256;
/** @brief Complete Ethernet frame size, including both application spans. */
constexpr int kFrame = kNetwork + kCpu + kGpu;
/** @brief Queue identity per port and UDP steering port used by this fixture. */
constexpr uint16_t kQueue = 1, kUdp = 7796;

/** @brief Reads a required deployment setting or an explicitly supplied default. */
std::string setting(const char* name, const char* fallback = nullptr) {
  const char* value = std::getenv(name);
  if (value && *value) return value;
  if (fallback) return fallback;
  throw std::runtime_error(std::string("Missing setting: ") + name);
}

/** @brief Converts a failed test condition into a diagnostic and stack unwinding. */
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/** @brief Requires successful CUDA operations, preserving their error text. */
void cuda_check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

/** @brief Parses a textual MAC into the six binary bytes required by DAQIRI. */
std::array<char, 6> mac(const std::string& text) {
  unsigned int bytes[6];
  char extra;
  require(std::sscanf(text.c_str(), "%x:%x:%x:%x:%x:%x%c", &bytes[0], &bytes[1], &bytes[2],
                      &bytes[3], &bytes[4], &bytes[5], &extra) == 6,
          "Invalid MAC: " + text);
  std::array<char, 6> result{};
  for (int i = 0; i < 6; ++i) {
    require(bytes[i] <= 255, "Invalid MAC byte");
    result[i] = static_cast<char>(bytes[i]);
  }
  return result;
}

/**
 * @brief Adds an owned startup memory-region declaration to the configuration.
 * @param size Configured bytes per packet, not the backend's padded slot stride.
 * @param kind HUGE for CPU memory or DEVICE for GPU memory.
 * @param affinity NUMA node for HUGE, CUDA device index for DEVICE.
 * @note DAQIRI allocates/registers at init.
 */
void add_region(daqiri::NetworkConfig& config, const char* name, int size, daqiri::MemoryKind kind,
                int affinity) {
  daqiri::MemoryRegionConfig region{};
  region.name_ = name;
  region.kind_ = kind;
  region.affinity_ = affinity;
  region.buf_size_ = size;
  region.num_bufs_ = kSlots;
  region.owned_ = true;
  config.mrs_.emplace(name, region);
}

/** @brief Shuts down an initialized session after its local burst owners unwind. */
struct Session {
  ~Session() {
    daqiri::shutdown();
  }
};
/** @brief Releases unsubmitted TX metadata or acquired slots on early failure. */
struct TxLoan {
  daqiri::BurstParams* burst;
  bool acquired = false;
  ~TxLoan() {
    if (!burst) return;
    if (acquired)
      daqiri::free_all_packets_and_burst_tx(burst);
    else
      daqiri::free_tx_metadata(burst);
  }
};
/** @brief Returns the received packet slots and metadata exactly once. */
struct RxLoan {
  daqiri::BurstParams* burst;
  ~RxLoan() {
    daqiri::free_all_packets_and_burst_rx(burst);
  }
};

/**
 * @brief Executes one real TX-to-cable-to-RX acceptance case.
 * @param regions Three-region reproduction or two-region positive control.
 * @throws std::runtime_error on configuration, CUDA, timeout or integrity failure.
 * @note Both cases send the same packet in a fresh process.
 */
void run(int regions) {
  // 1. Resolve physical deployment facts; packet addressing does not use ARP.
  require(regions == 2 || regions == 3, "RX region count must be 2 or 3");
  const auto tx_bdf = setting("DAQIRI_PLATFORM_TX_BDF");
  const auto rx_bdf = setting("DAQIRI_PLATFORM_RX_BDF");
  require(tx_bdf != rx_bdf, "Use two distinct cabled PCI functions; no hardware loopback");
  auto source_mac = mac(setting("DAQIRI_PLATFORM_TX_MAC"));
  auto destination_mac = mac(setting("DAQIRI_PLATFORM_RX_MAC"));
  in_addr source{}, destination{};
  require(inet_pton(AF_INET, setting("DAQIRI_PLATFORM_TX_IPV4").c_str(), &source) == 1,
          "Invalid TX IPv4");
  require(inet_pton(AF_INET, setting("DAQIRI_PLATFORM_RX_IPV4").c_str(), &destination) == 1,
          "Invalid RX IPv4");
  const int gpu = std::stoi(setting("DAQIRI_PLATFORM_GPU", "0"));
  const int numa = std::stoi(setting("DAQIRI_PLATFORM_NUMA", "0"));
  cuda_check(cudaSetDevice(gpu));
  // 2. Declare owned CPU/device regions. The NIC will scatter into RX-local buffers.
  daqiri::NetworkConfig config{};
  config.common_.version = 1;
  config.common_.dir = daqiri::Direction::TX_RX;
  config.common_.stream_type = daqiri::StreamType::RAW;
  config.common_.engine = daqiri::EngineType::IBVERBS;
  config.common_.master_core_ = std::stoi(setting("DAQIRI_PLATFORM_MASTER_CPU", "3"));
  config.tx_meta_buffers_ = config.rx_meta_buffers_ = 256;
  add_region(config, "tx-prefix", kNetwork + kCpu, daqiri::MemoryKind::HUGE, numa);
  add_region(config, "tx-gpu", kGpu, daqiri::MemoryKind::DEVICE, gpu);
  if (regions == 3) {
    add_region(config, "rx-network", kNetwork, daqiri::MemoryKind::HUGE, numa);
    add_region(config, "rx-cpu", kCpu, daqiri::MemoryKind::HUGE, numa);
  } else {
    add_region(config, "rx-prefix", kNetwork + kCpu, daqiri::MemoryKind::HUGE, numa);
  }
  add_region(config, "rx-gpu", kGpu, daqiri::MemoryKind::DEVICE, gpu);
  // 3. Connect ordered region names to queues; isolate RX and steer UDP to it.
  daqiri::InterfaceConfig tx{}, rx{};
  tx.name_ = "repro-tx";
  tx.address_ = tx_bdf;
  rx.name_ = "repro-rx";
  rx.address_ = rx_bdf;
  tx.rx_.flow_isolation_ = rx.rx_.flow_isolation_ = true;
  daqiri::TxQueueConfig tx_queue{};
  tx_queue.common_.name_ = "tx";
  tx_queue.common_.id_ = kQueue;
  tx_queue.common_.cpu_core_ = setting("DAQIRI_PLATFORM_TX_CPU", "1");
  tx_queue.common_.batch_size_ = 1;
  tx_queue.common_.mrs_ = {"tx-prefix", "tx-gpu"};
  tx_queue.poll_mode_ = daqiri::QueuePollMode::INDIRECT;
  tx.tx_.queues_.push_back(tx_queue);
  daqiri::RxQueueConfig rx_queue{};
  rx_queue.common_.name_ = "rx";
  rx_queue.common_.id_ = kQueue;
  rx_queue.common_.cpu_core_ = setting("DAQIRI_PLATFORM_RX_CPU", "5");
  rx_queue.common_.batch_size_ = 1;
  rx_queue.common_.mrs_ = regions == 3 ? std::vector<std::string>{"rx-network", "rx-cpu", "rx-gpu"}
                                       : std::vector<std::string>{"rx-prefix", "rx-gpu"};
  rx_queue.poll_mode_ = daqiri::QueuePollMode::INDIRECT;
  rx.rx_.queues_.push_back(rx_queue);
  daqiri::FlowConfig flow{};
  flow.name_ = "gpu-data";
  flow.id_ = 1;
  flow.action_.type_ = daqiri::FlowType::QUEUE;
  flow.action_.id_ = kQueue;
  flow.match_.udp_dst_ = kUdp;
  rx.rx_.flows_.push_back(flow);
  config.ifs_ = {tx, rx};
  std::cout << "Static worker queues, RX regions=" << regions << '\n';
  // 4. Initialize all configured resources and acquire one TX packet.
  require(daqiri::daqiri_init(config) == daqiri::Status::SUCCESS, "daqiri_init failed");
  Session session;
  const int tx_port = daqiri::get_port_id("repro-tx");
  const int rx_port = daqiri::get_port_id("repro-rx");
  require(tx_port >= 0 && rx_port >= 0, "Missing port");
  TxLoan outgoing{daqiri::create_tx_burst_params()};
  require(outgoing.burst != nullptr, "TX metadata allocation failed");
  daqiri::set_header(outgoing.burst, tx_port, kQueue, 1, 2);
  require(daqiri::get_tx_packet_burst(outgoing.burst) == daqiri::Status::SUCCESS,
          "TX packet acquisition failed");
  outgoing.acquired = true;
  // 5. Fill the CPU application span after 42 network bytes and the device payload.
  auto* prefix = static_cast<char*>(daqiri::get_segment_packet_ptr(outgoing.burst, 0, 0));
  std::memset(prefix, 0, kNetwork + kCpu);
  std::array<unsigned char, kCpu> cpu{};
  std::vector<unsigned char> expected(kGpu);
  for (int i = 0; i < kCpu; ++i) cpu[i] = static_cast<unsigned char>(i + 17);
  for (int i = 0; i < kGpu; ++i) expected[i] = static_cast<unsigned char>(i * 37 + 13);
  std::memcpy(prefix + kNetwork, cpu.data(), cpu.size());
  cuda_check(cudaMemcpy(daqiri::get_segment_packet_ptr(outgoing.burst, 1, 0), expected.data(),
                        expected.size(), cudaMemcpyHostToDevice));
  // 6. Describe the full frame and both TX segment lengths before transferring ownership.
  require(
      daqiri::set_eth_header(outgoing.burst, 0, destination_mac.data()) == daqiri::Status::SUCCESS,
      "Ethernet header failed");
  std::memcpy(prefix + 6, source_mac.data(), source_mac.size());
  prefix[14 + 8] = 64;  // IPv4 TTL; addresses are already in network byte order.
  require(daqiri::set_ipv4_header(outgoing.burst, 0, kFrame - 14, 17, source.s_addr,
                                  destination.s_addr) == daqiri::Status::SUCCESS,
          "IPv4 header failed");
  require(
      daqiri::set_udp_header(outgoing.burst, 0, kFrame - 34, kUdp, kUdp) == daqiri::Status::SUCCESS,
      "UDP header failed");
  require(daqiri::set_packet_lengths(outgoing.burst, 0, {kNetwork + kCpu, kGpu}) ==
              daqiri::Status::SUCCESS,
          "TX lengths failed");
  const auto sent = daqiri::send_tx_burst(outgoing.burst);
  if (sent == daqiri::Status::SUCCESS || sent == daqiri::Status::NO_SPACE_AVAILABLE)
    outgoing.burst = nullptr;  // Both outcomes consume indirect TX ownership.
  require(sent == daqiri::Status::SUCCESS, "TX submit failed");
  // 7. Wait for an actual received burst; timeout is not a metadata reproduction.
  daqiri::BurstParams* incoming = nullptr;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (daqiri::get_rx_burst(&incoming, rx_port, kQueue) != daqiri::Status::SUCCESS) {
    require(std::chrono::steady_clock::now() < deadline, "RX timed out; check cable/flow/MTU");
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  require(incoming != nullptr, "RX returned null burst");
  RxLoan received{incoming};
  // 8. Check the advertised segment count and arrays before any segment getter.
  std::cout << "RX packets=" << daqiri::get_num_packets(incoming)
            << " num_segs=" << incoming->hdr.hdr.num_segs << '\n';
  require(incoming->hdr.hdr.num_segs == regions, "Unexpected RX segment count");
  bool complete = true;
  for (int s = 0; s < regions; ++s) {
    std::cout << "segment=" << s << " pkts_array=" << incoming->pkts[s]
              << " lengths_array=" << incoming->pkt_lens[s] << '\n';
    complete = complete && incoming->pkts[s] && incoming->pkt_lens[s];
  }
  require(complete, "RX declares " + std::to_string(regions) +
                        " segments but pointer/length arrays are missing; getters not called");
  // 9. Only accessible metadata permits length, residence and byte-integrity checks.
  const std::vector<int> sizes = regions == 3 ? std::vector<int>{kNetwork, kCpu, kGpu}
                                              : std::vector<int>{kNetwork + kCpu, kGpu};
  for (int s = 0; s < regions; ++s) {
    require(daqiri::get_segment_packet_ptr(incoming, s, 0) != nullptr, "Null segment buffer");
    require(daqiri::get_segment_packet_length(incoming, s, 0) == sizes[s],
            "Incorrect scatter length for segment " + std::to_string(s));
  }
  const auto* received_cpu =
      static_cast<const char*>(daqiri::get_segment_packet_ptr(incoming, regions == 3 ? 1 : 0, 0));
  if (regions == 2) received_cpu += kNetwork;
  require(std::memcmp(received_cpu, cpu.data(), cpu.size()) == 0, "CPU bytes differ");
  auto* device = daqiri::get_segment_packet_ptr(incoming, regions - 1, 0);
  cudaPointerAttributes attributes{};
  cuda_check(cudaPointerGetAttributes(&attributes, device));
  require(attributes.type == cudaMemoryTypeDevice && attributes.device == gpu,
          "RX payload is not device memory");
  std::vector<unsigned char> actual(kGpu);
  cuda_check(cudaMemcpy(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost));
  require(actual == expected, "GPU bytes differ");
  // 10. Local owners return RX/TX bursts before the session shuts down.
  std::cout << "PASS: exact CPU/GPU byte integrity\n";
}
}  // namespace

/** @brief Runs the selected case; returns 0 on success and 1 with a failure diagnostic. */
int main(int argc, char** argv) {
  try {
    require(argc <= 2, "Usage: reproducer [2|3]");
    run(argc == 2 ? std::stoi(argv[1]) : 3);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}