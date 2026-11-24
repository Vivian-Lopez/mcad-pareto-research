#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace runner {

// Omitted fields use the selected thesis workload's defaults.
struct BenchmarkConfig {
    std::string workload_type;
    std::optional<int> M;
    std::optional<int> N;
    std::optional<std::uint32_t> seed;
};

struct BenchmarkSummary {
    double result;
    double mean_runtime_seconds; // Mean timed benchmark execution, excluding queue delay.
};

// Implement this boundary in the coordinator or its transport adapter.
// Report unsuccessful operations via std::runtime_error with a user-facing reason.
class CoordinatorClient {
public:
    virtual ~CoordinatorClient() = default;

    // Create one distinct job per call. Return its opaque, coordinator-issued ID.
    virtual std::string submit(const BenchmarkConfig& config) = 0;
    // Return a completed measurement. Report unknown, unfinished or failed jobs
    // via the error contract above. The CLI performs a single lookup.
    virtual BenchmarkSummary result(std::string_view job_id) = 0;
};

} // namespace runner
