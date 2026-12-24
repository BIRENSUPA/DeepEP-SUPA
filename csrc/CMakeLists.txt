cmake_minimum_required(VERSION 3.10)
project(deep_ep LANGUAGES C CXX SUPA)

function(run_python OUTPUT_VAR PYTHON_CODE ERROR_MSG)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} "-c" "${PYTHON_CODE}"
    RESULT_VARIABLE _RESULT
    OUTPUT_VARIABLE _OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(NOT _RESULT EQUAL 0)
    message(FATAL_ERROR "${ERROR_MSG}")
  endif()
  set(${OUTPUT_VAR} ${_OUTPUT} PARENT_SCOPE)
endfunction()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
message(STATUS "Found Python executable at ${Python3_EXECUTABLE}")
message(STATUS "Found Python libraries at ${Python3_LIBRARY_DIRS}")
link_directories("${Python3_LIBRARY_DIRS}")
list(APPEND COMMON_HEADER_DIRS ${Python3_INCLUDE_DIRS})

run_python(TORCH_DIR
  "import os; import torch; print(os.path.dirname(torch.__file__), end='')"
  "Torch config Error"
)
run_python(TORCH_VERSION
  "import torch; print(torch.__version__, end='')"
  "Failed to get PyTorch version"
)
run_python(TORCH_LIB_PATH
  "import torch, os; print(os.path.dirname(torch.__file__) + '/lib', end='')"
  "Failed to get PyTorch lib path"
)


if(TORCH_VERSION VERSION_LESS "1.5.0")
  message(FATAL_ERROR "PyTorch >= 1.5.0 is needed for TorchScript mode.")
endif()

list(APPEND CMAKE_PREFIX_PATH "${TORCH_DIR}/../torch_supa" "${TORCH_DIR}")
set(USE_SYSTEM_NVTX ON)
set(nvtx3_dir ${3RDPARTY_DIR}/NVTX/include)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)
find_package(TorchBR REQUIRED)
find_package(Torch REQUIRED)
include_directories(${TORCH_INCLUDE_DIRS} ${TORCHBR_INCLUDE_DIRS})


add_subdirectory(kernels)
link_directories(${TORCHBR_LIBRARY_DIRS} ${TORCH_LIBRARY_DIRS} ${TORCH_LIB_PATH})

pybind11_add_module(deep_ep_cpp deep_ep.cpp log.cpp)
target_include_directories(deep_ep_cpp BEFORE PRIVATE ${TORCHBR_INCLUDE_DIRS})
target_include_directories(deep_ep_cpp PRIVATE ${BIREN_HOME}/supa/include)
if(NOT DISABLE_BRSHMEM)
  target_include_directories(deep_ep_cpp PRIVATE
    ${BRSHMEM_DIR}/include
    ${BRSHMEM_DIR}/include/non_abi
  )
endif()
target_link_libraries(deep_ep_cpp
    PRIVATE
    supart
    -lrt
    torch_supa
    torch_python
    deepEP_kernel)

set_target_properties(deep_ep_cpp PROPERTIES
    BUILD_RPATH "${TORCH_LIB_PATH};${TORCHBR_LIBRARY_DIRS}"
    INSTALL_RPATH "\$ORIGIN"
    LINK_FLAGS "-Wl,-rpath,\$ORIGIN"
)
