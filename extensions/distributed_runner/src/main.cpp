#include "cli.hpp"

#include <iostream>

int main(int argc, char* argv[]) {
    const std::span args{argv, static_cast<std::size_t>(argc)};
    // Supply the coordinator adapter here once it is available.
    return runner::run_cli(args.empty() ? args : args.subspan(1), nullptr, std::cout, std::cerr);
}
