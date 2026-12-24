# =============================================================================
# deepEP_kernel - SUPA device library
# SUPAToolkit is found in root CMakeLists.txt
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Build metadata (Git revision, timestamp)
# -----------------------------------------------------------------------------
string(TIMESTAMP CURRENT_DATE_TIME "%Y-%m-%d %H:%M:%S")
find_package(Git)
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse --abbrev-ref HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_REVISION
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  execute_process(
    COMMAND ${GIT_EXECUTABLE} log --oneline
    COMMAND wc -l
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_COMMIT_COUNT
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  execute_process(
    COMMAND ${GIT_EXECUTABLE} log -1 --format=%H
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_COMMIT_ID
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DBUILD_ID=${BUILD_ID} -DBUILD_DATE_TIME=\"${CURRENT_DATE_TIME}\" \
  -DCOMMIT_ID=${GIT_REVISION} -DBUILD_TYPE=${CMAKE_BUILD_TYPE} -DCOMMIT_COUNT=${GIT_COMMIT_COUNT}")

# -----------------------------------------------------------------------------
# 2. Coverage (optional)
# -----------------------------------------------------------------------------
if(ENABLE_COVERAGE)
  add_compile_options(--coverage)
endif()

# -----------------------------------------------------------------------------
# 3. SUPA library target
# -----------------------------------------------------------------------------

set(kernels_source
  runtime.su
  layout.su
  intranode.su
)


if(NOT DISABLE_BRSHMEM)
  list(APPEND kernels_source
    internode.su
    internode_ll.su
  )
endif()

add_supa_library(deepEP_kernel SHARED ${kernels_source})

# -----------------------------------------------------------------------------
# 4. Include directories
# -----------------------------------------------------------------------------
target_include_directories(deepEP_kernel BEFORE PRIVATE ${TORCHBR_INCLUDE_DIRS})
target_include_directories(deepEP_kernel PRIVATE
  ${BIREN_HOME}/supa/include
  ${BRSHMEM_DIR}/include
  ${BRSHMEM_DIR}/include/non_abi
)

# -----------------------------------------------------------------------------
# 5. SUPA compile/link options (PRIVATE to avoid propagating to C++ targets)
# -----------------------------------------------------------------------------
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    # -DNDEBUG: with -gsupa, cooperative_groups' _SUPA_CG_ABORT()=assert(0) would
    # emit a __PRETTY_FUNCTION__ symbol into the MIRA that bicc cannot parse
    # ("expected type"). -DNDEBUG turns assert() into a no-op, eliminating that
    # symbol — same release semantics.
    target_compile_options(deepEP_kernel PRIVATE -fgpu-rdc -gsupa -fsupa-device-opt -use-mira=true -DNDEBUG)
    target_link_options(deepEP_kernel PRIVATE -fgpu-rdc --supa-link -gsupa -fsupa-device-opt -use-mira=true)
else()
    target_compile_options(deepEP_kernel PRIVATE -fgpu-rdc -use-mira=true)
    target_link_options(deepEP_kernel PRIVATE -fgpu-rdc --supa-link -use-mira=true)
endif()

# brcc needs --supa-path for libdevice (libsupadevice.mira.arch_20.bc)
if(DEFINED ENV{SUPA_PATH})
  set(SUPA_PATH_VAL "$ENV{SUPA_PATH}")
elseif(BIREN_HOME)
  set(SUPA_PATH_VAL "${BIREN_HOME}/supa")
else()
  set(SUPA_PATH_VAL "")
endif()
if(SUPA_PATH_VAL)
  target_compile_options(deepEP_kernel PRIVATE "--supa-path=${SUPA_PATH_VAL}")
  target_link_options(deepEP_kernel PRIVATE "--supa-path=${SUPA_PATH_VAL}")
endif()

# -----------------------------------------------------------------------------
# 6. Link libraries (supart, rt)
# -----------------------------------------------------------------------------
target_link_libraries(deepEP_kernel PRIVATE supart -lrt)

# -----------------------------------------------------------------------------
# 7. BRSHMEM (optional)
# Device symbols (e.g. brshmemi_device_state_d) are in libbrshmem_device.a
# -----------------------------------------------------------------------------
if(NOT DISABLE_BRSHMEM AND BRSHMEM_DIR)
  set(BRSHMEM_LIB_DIR "${BRSHMEM_DIR}/lib")
  set(BRSHMEM_DEVICE_LIB "${BRSHMEM_LIB_DIR}/libbrshmem_device.a")

  file(GLOB BRSHMEM_HOST_LIBS "${BRSHMEM_LIB_DIR}/libbrshmem_host.so*")
  if(BRSHMEM_HOST_LIBS)
    list(GET BRSHMEM_HOST_LIBS 0 BRSHMEM_HOST_LIB)
    get_filename_component(BRSHMEM_HOST_LIB_NAME ${BRSHMEM_HOST_LIB} NAME)
  else()
    set(BRSHMEM_HOST_LIB_NAME "libbrshmem_host.so")
  endif()

  if(NOT EXISTS "${BRSHMEM_DEVICE_LIB}")
    message(FATAL_ERROR "BRSHMEM device lib not found: ${BRSHMEM_DEVICE_LIB}")
  endif()

  target_link_directories(deepEP_kernel PRIVATE ${BRSHMEM_LIB_DIR})
  target_link_libraries(deepEP_kernel PRIVATE
    "${BRSHMEM_DEVICE_LIB}"
    "-l:${BRSHMEM_HOST_LIB_NAME}")
  set_target_properties(deepEP_kernel PROPERTIES BUILD_RPATH "${BRSHMEM_LIB_DIR}")
endif()

# -----------------------------------------------------------------------------
# 8. Coverage link (optional)
# -----------------------------------------------------------------------------
if(ENABLE_COVERAGE)
  target_link_options(deepEP_kernel PRIVATE --coverage)
endif()
