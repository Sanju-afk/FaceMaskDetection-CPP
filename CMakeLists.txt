cmake_minimum_required(VERSION 3.10)
project(FaceMaskDetection)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 1. SETUP OPENCV ---
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# --- 2. SETUP TENSORFLOW LITE PATHS ---
set(TFLITE_SOURCE_DIR "/home/sanju/tf_build/tensorflow") 
set(TFLITE_BUILD_DIR "/home/sanju/tf_build/tensorflow/tflite_build")

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${TFLITE_SOURCE_DIR}
    ${TFLITE_BUILD_DIR}/_deps/flatbuffers-src/include  
    ${TFLITE_BUILD_DIR}/flatbuffers/include
    ${TFLITE_BUILD_DIR}/_deps/abseil-cpp-src
    ${TFLITE_SOURCE_DIR}/tensorflow/lite/tools/make/downloads/absl
    ${TFLITE_BUILD_DIR}/_deps/ruy-src
    ${TFLITE_BUILD_DIR}/_deps/farmhash-src/src  # Added Farmhash headers
)

# --- 3. GATHER LIBRARIES ---

# A. Main TFLite & Basic Deps
set(LIB_TENSORFLOW  "${TFLITE_BUILD_DIR}/libtensorflow-lite.a")
set(LIB_PTHREADPOOL "${TFLITE_BUILD_DIR}/pthreadpool/libpthreadpool.a")
set(LIB_FLATBUFFERS "${TFLITE_BUILD_DIR}/_deps/flatbuffers-build/libflatbuffers.a")

# B. Farmhash (The path you just found!)
set(LIB_FARMHASH    "/home/sanju/tf_build/tensorflow/tflite_build/_deps/farmhash-build/libfarmhash.a")

# C. FFT Libraries (With specific exclusion to fix duplicates)
file(GLOB LIB_FFT_ALL "${TFLITE_BUILD_DIR}/_deps/fft2d-build/*.a")
# This command REMOVES the conflicting 'fft4f2d' library from our list
list(FILTER LIB_FFT_ALL EXCLUDE REGEX "fft4f2d")

# D. Ruy & CpuInfo (Grab all)
file(GLOB LIB_RUY_ALL "${TFLITE_BUILD_DIR}/_deps/ruy-build/ruy/*.a")
file(GLOB LIB_CPUINFO_ALL "${TFLITE_BUILD_DIR}/_deps/cpuinfo-build/*.a")

# --- 4. SOURCE FILES ---
set(SOURCES
    src/main.cpp
    src/InferenceEngine.cpp
    src/Utils.cpp
)

# --- 5. CREATE EXECUTABLE ---
add_executable(FaceMaskApp ${SOURCES})

# --- 6. LINKING (The "Magic Circle") ---
# We use "--start-group" and "--end-group". This tells the linker:
# "Keep cycling through these libraries until you match every function."
target_link_libraries(FaceMaskApp
    ${OpenCV_LIBS}
    -Wl,--start-group
        ${LIB_TENSORFLOW}
        ${LIB_PTHREADPOOL}
        ${LIB_FLATBUFFERS}
        ${LIB_FARMHASH}
        ${LIB_FFT_ALL}
        ${LIB_RUY_ALL}
        ${LIB_CPUINFO_ALL}
    -Wl,--end-group
    pthread
    dl
)
