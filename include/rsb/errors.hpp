#pragma once
#include <stdexcept>
namespace rsb {
// Exit codes follow the experiment contract: 2 configuration, 3 correctness,
// 4 CUDA/execution, 5 result writing. The orchestrator gates on these, not on stdout.
struct ConfigError:std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct CorrectnessError:std::runtime_error { using std::runtime_error::runtime_error; };
struct WriteError:std::runtime_error { using std::runtime_error::runtime_error; };
}
