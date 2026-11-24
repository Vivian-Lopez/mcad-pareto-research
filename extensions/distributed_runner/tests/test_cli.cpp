#include "cli.hpp"
#include "coordinator_client.hpp"

#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const std::string& message) {
    if (!ok) {
        throw std::logic_error(message);
    }
}

struct RecordingClient final : runner::CoordinatorClient {
    std::vector<runner::BenchmarkConfig> submissions;
    std::string requested_id;

    std::string submit(const runner::BenchmarkConfig& config) override {
        submissions.push_back(config);
        if (config.workload_type == "asian") {
            throw std::runtime_error("submission unavailable");
        }
        return submissions.size() == 1 ? "opaque-97" : "opaque-14";
    }

    runner::BenchmarkSummary result(std::string_view id) override {
        requested_id = id;
        if (id != "opaque-97") {
            throw std::runtime_error("job still pending");
        }
        return {12.75, 0.03125};
    }
};

struct Response {
    int code;
    std::string out;
    std::string err;
};

Response run(std::initializer_list<const char*> args, runner::CoordinatorClient* client = nullptr) {
    std::ostringstream out, err;
    int code = runner::run_cli({args.begin(), args.size()}, client, out, err);
    return {code, out.str(), err.str()};
}

void test_submit() {
    RecordingClient client;
    auto reply = run({"submit", "european_local_vol", "N=252", "seed=0", "M=100",
                      "european_local_vol", "M=100", "N=252", "seed=0"}, &client);
    check(reply.code == 0 && reply.err.empty() && reply.out == "opaque-97\nopaque-14\n",
          "expected both coordinator IDs in order");
    check(client.submissions.size() == 2, "expected two submissions");
    for (const auto& config : client.submissions) {
        check(config.workload_type == "european_local_vol" && config.M == 100 &&
              config.N == 252 && config.seed == 0, "incorrect configuration");
    }

    RecordingClient partial;
    reply = run({"submit", "european", "seed=4294967295", "asian", "european"}, &partial);
    check(reply.code == 1 && reply.out == "opaque-97\n" &&
          reply.err.find("submission unavailable") != std::string::npos,
          "preserve acknowledged IDs on partial failure");
    check(partial.submissions.size() == 2, "stop submitting on coordinator error");
    const auto& european = partial.submissions.front();
    check(!european.M && !european.N && european.seed == 4294967295u, "optional overrides");
    const auto& asian = partial.submissions.back();
    check(asian.workload_type == "asian" && !asian.M && !asian.N && !asian.seed,
          "a new workload starts with no overrides");
}

void test_usage_errors() {
    RecordingClient client;
    auto invalid = [&](std::initializer_list<const char*> args, std::string_view detail) {
        const auto r = run(args, &client);
        check(r.code == 2 && r.out.empty() && r.err.find(detail) != std::string::npos,
              "expected usage error mentioning " + std::string(detail) + ", got " + r.err);
    };
    invalid({}, "command");
    invalid({"start"}, "start");
    invalid({"submit"}, "workload");
    invalid({"submit", "asian", "europea"}, "europea");
    invalid({"submit", "N=1"}, "before");
    invalid({"submit", "european", "path=1"}, "path");
    invalid({"submit", "european", "N=1", "N=2"}, "duplicate");
    for (const char* field : {"M=", "M=0", "M=-1", "N=0", "N=1.5", "seed=42x",
                              "seed=-1", "seed=4294967296", "M=999999999999999999999"}) {
        invalid({"submit", "asian", "european", field}, field);
    }
    invalid({"result"}, "job ID");
    invalid({"result", "--"}, "job ID");
    invalid({"result", " "}, "job ID");
    invalid({"result", "one", "two"}, "job ID");
    check(client.submissions.empty() && client.requested_id.empty(), "invalid input reached client");
}

void test_lookup_and_help() {
    RecordingClient client;
    auto r = run({"result", "opaque-97"}, &client);
    check(client.requested_id == "opaque-97" && r.code == 0 && r.err.empty() &&
          r.out == "Job opaque-97\nResult: 12.75\nMean runtime (s): 0.03125\n", "result output");
    r = run({"result", "other"}, &client);
    check(r.code == 1 && r.out.empty() && r.err.find("still pending") != std::string::npos,
          "lookup error");
    r = run({"result", "--", "--help"}, &client);
    check(client.requested_id == "--help" && r.code == 1, "literal opaque ID");
    r = run({"--help"});
    check(r.code == 0 && r.err.empty() && r.out.find("submit") != std::string::npos &&
          r.out.find("result") != std::string::npos, "help without coordinator");
    for (const char* command : {"submit", "result"}) {
        r = run({command, "european"});
        check(r.code == 1 && r.out.empty() && r.err.find("no coordinator") != std::string::npos,
              "disconnected command");
    }
}

} // namespace

int main() {
    try {
        test_submit();
        test_usage_errors();
        test_lookup_and_help();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
