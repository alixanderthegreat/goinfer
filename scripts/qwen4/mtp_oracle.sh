#!/bin/bash
# Usage: scripts/qwen4/mtp_oracle.sh LLAMA_CPP_DIR
# Builds mtp_oracle (mtp_oracle.cpp) inside a llama.cpp checkout, CPU only, as an extra example target: it copies the source into
# examples/mtp-oracle and adds the directory once. The binary lands in LLAMA_CPP_DIR/build-cpu/bin/mtp-oracle.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
llama=$(cd "$1" && pwd)
mkdir -p "$llama/examples/mtp-oracle"
cp "$here/mtp_oracle.cpp" "$llama/examples/mtp-oracle/"
cat > "$llama/examples/mtp-oracle/CMakeLists.txt" <<'CM'
set(TARGET mtp-oracle)
add_executable(${TARGET} mtp_oracle.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
CM
grep -q 'add_subdirectory(mtp-oracle)' "$llama/examples/CMakeLists.txt" || echo 'add_subdirectory(mtp-oracle)' >> "$llama/examples/CMakeLists.txt"
cmake -S "$llama" -B "$llama/build-cpu" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
	-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_BUILD_EXAMPLES=ON \
	-DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$llama/build-cpu" -j"$(nproc)" --target mtp-oracle
