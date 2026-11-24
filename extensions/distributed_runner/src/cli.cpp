#include "cli.hpp"
#include "coordinator_client.hpp"

#include <charconv>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <variant>
#include <vector>

namespace runner {
namespace {

using Args = std::span<const char* const>;
using Batch = std::vector<BenchmarkConfig>;
struct Help {};
struct Lookup { std::string_view id; };
using Command = std::variant<Help, Batch, Lookup>;

constexpr std::string_view help = R"(Usage:
  distributed_runner submit WORKLOAD [M=PATHS] [N=STEPS] [seed=SEED] ...
  distributed_runner result [--] JOB_ID
  distributed_runner --help

Each workload starts a new configuration, including repeats.
Workloads: european, asian, european_local_vol
M and N are positive decimal integers. seed is an unsigned 32-bit decimal integer.
Omitted fields use the selected workload's defaults.

Examples:
  distributed_runner submit european M=10000 seed=42 asian N=252
  distributed_runner result job-17
)";

bool is_help(std::string_view arg) {
    return arg == "--help" || arg == "-h";
}

template<class T>
void set_integer(std::optional<T>& field, std::string_view key, std::string_view text, T minimum) {
    if (field) {
        throw std::invalid_argument("duplicate field '" + std::string(key) + "'");
    }

    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < minimum) {
        throw std::invalid_argument("invalid '" + std::string(key) + "=" + std::string(text)
                                    + "' (expected a decimal integer from " + std::to_string(minimum)
                                    + " to " + std::to_string(std::numeric_limits<T>::max()) + ")");
    }
    field = value;
}

Batch parse_batch(Args args) {
    if (args.empty()) {
        throw std::invalid_argument("submit requires at least one workload");
    }

    Batch configs;
    for (std::string_view token : args) {
        const auto equal = token.find('=');
        if (equal == token.npos) {
            if (token != "european" && token != "asian" && token != "european_local_vol") {
                throw std::invalid_argument("unknown workload '" + std::string(token) + "'");
            }
            configs.push_back({std::string(token), {}, {}, {}});
            continue;
        }

        if (configs.empty()) {
            throw std::invalid_argument("expected a workload before '" + std::string(token) + "'");
        }
        auto& config = configs.back();
        const auto key = token.substr(0, equal);
        const auto value = token.substr(equal + 1);
        if (key == "M") {
            set_integer(config.M, key, value, 1);
        } else if (key == "N") {
            set_integer(config.N, key, value, 1);
        } else if (key == "seed") {
            set_integer(config.seed, key, value, std::uint32_t{0});
        } else {
            throw std::invalid_argument("unknown configuration field '" + std::string(key) + "'");
        }
    }
    return configs;
}

Command parse(Args args) {
    if (args.empty()) {
        throw std::invalid_argument("expected a command");
    }
    const std::string_view command = args.front();
    auto rest = args.subspan(1);
    if ((is_help(command) && rest.empty()) ||
        ((command == "submit" || command == "result") && rest.size() == 1 && is_help(rest.front()))) {
        return Help{};
    }
    if (command == "submit") {
        return parse_batch(rest);
    }
    if (command == "result") {
        if (!rest.empty() && std::string_view(rest.front()) == "--") {
            rest = rest.subspan(1);
        }
        if (rest.size() != 1) {
            throw std::invalid_argument("result requires one job ID");
        }
        const std::string_view id = rest.front();
        if (id.find_first_not_of(" \t\n\v\f\r") == id.npos) {
            throw std::invalid_argument("result requires a nonblank job ID");
        }
        return Lookup{id};
    }
    throw std::invalid_argument("unknown command '" + std::string(command) + "'");
}

} // namespace

int run_cli(Args args, CoordinatorClient* client, std::ostream& out, std::ostream& err) {
    Command command;
    try {
        command = parse(args);
    } catch (const std::invalid_argument& e) {
        err << "error: " << e.what() << "\nTry 'distributed_runner --help'.\n";
        return 2;
    }

    if (std::holds_alternative<Help>(command)) {
        out << help;
        return 0;
    }
    if (!client) {
        err << "error: no coordinator connected\n";
        return 1;
    }
    try {
        if (const auto* batch = std::get_if<Batch>(&command)) {
            for (const auto& config : *batch) {
                const auto id = client->submit(config);
                out << id << '\n';
            }
        } else {
            const auto id = std::get<Lookup>(command).id;
            const auto summary = client->result(id);
            out << "Job " << id << "\nResult: " << summary.result
                << "\nMean runtime (s): " << summary.mean_runtime_seconds << '\n';
        }
    } catch (const std::runtime_error& e) {
        err << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace runner
