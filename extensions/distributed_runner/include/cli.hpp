#pragma once

#include <iosfwd>
#include <span>

namespace runner {

class CoordinatorClient;

// args excludes the executable name. client is borrowed and may be null until wired.
int run_cli(std::span<const char* const> args, CoordinatorClient* client,
            std::ostream& out, std::ostream& err);

} // namespace runner
