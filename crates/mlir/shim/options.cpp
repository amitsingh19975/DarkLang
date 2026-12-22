// LLVM's C API parses command line options but throws the errors away, so a misspelled option does nothing.
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <cstring>
#include <string>

// Returns false and writes LLVM's message into `error` when an option is rejected.
extern "C" bool dark_llvm_parse_options(int argc, const char *const *argv, char *error, size_t size) {
  std::string message;
  llvm::raw_string_ostream stream(message);
  bool ok = llvm::cl::ParseCommandLineOptions(argc, argv, "", &stream);
  stream.flush();
  if (!ok && size > 0) {
    std::strncpy(error, message.c_str(), size - 1);
    error[size - 1] = '\0';
  }
  return ok;
}
