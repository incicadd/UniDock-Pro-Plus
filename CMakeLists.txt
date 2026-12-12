cmake_minimum_required(VERSION 3.16)

project(
  UniDock-Pro+
  VERSION 1.0.0
  DESCRIPTION "All-in-one Ultra-large screening toolkit (modified from UniDock-Pro)"
  HOMEPAGE_URL "https://github.com/incicadd/UniDock-Pro-Plus/"
  LANGUAGES CXX CUDA)
set(VINA_BIN_NAME udpp)

# Make sure the default is a release build
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Keep line numbers in the release build, so the backtrace printed on a fatal signal can be
# resolved with addr2line. This only grows the binary: the optimisation level and NDEBUG are
# unchanged, and for nvcc -g covers host code only (device debug would be -G, as in Debug above).
string(APPEND CMAKE_CXX_FLAGS_RELEASE " -g")
string(APPEND CMAKE_CUDA_FLAGS_RELEASE " -g")

# >>>>>> Language Configuration Begin
set(CMAKE_CXX_STANDARD 14)

set(CMAKE_CUDA_FLAGS_DEBUG "-g -G")
option(Boost_USE_STATIC_LIBS "Whether to use static libs for boost" OFF)

include(CheckLanguage)
check_language(CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # https://en.wikipedia.org/wiki/CUDA#GPUs_supported
  set(CMAKE_CUDA_ARCHITECTURES
    70 # V100
    75 # RTX 20, T4
    80 # A100, A800
    86 # RTX 30
    89 # RTX 40, L40
    90 # H100
    120 # RTX 50
  )
endif()

# Add fast math for release build
option(BUILD_FAST_MATH "Build in fast math mode" ON)

if(BUILD_FAST_MATH)
  set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math")
  message(
    "CMAKE_CUDA_FLAGS_RELEASE updated for fast_math: ${CMAKE_CUDA_FLAGS_RELEASE}"
  )
endif()

# Add preprocessor definitions
add_compile_definitions(ENABLE_CUDA) # ENABLE_CUDA is required
add_compile_definitions(VERSION="v${PROJECT_VERSION}")

# >>>>>> Language Configuration End

# >>>>>> Dependencies Begin
include(FetchContent)

# OpenMP is used in main.cpp and in vina.cpp (ligand setup, pose refinement)

# >>> OpenMP
find_package(OpenMP REQUIRED)

# >>> CMake
option(FETCH_BOOST "Whether to use FetchContent to include boost" OFF)
set(REQUIRED_BOOST_COMPONENTS
  system thread serialization
  filesystem program_options timer
)

Set(FETCHCONTENT_QUIET FALSE) # Needed to print downloading progress

if(FETCH_BOOST)
  set(BOOST_ENABLE_CMAKE ON)
  set(BOOST_INCLUDE_LIBRARIES ${REQUIRED_BOOST_COMPONENTS})

  # downloading a compressed release speeds up the download
  FetchContent_Declare(
    Boost
    URL https://github.com/boostorg/boost/releases/download/boost-1.84.0/boost-1.84.0.tar.gz
    USES_TERMINAL_DOWNLOAD TRUE
    GIT_PROGRESS TRUE
    DOWNLOAD_NO_EXTRACT FALSE
  )
  FetchContent_MakeAvailable(Boost)
else()
  find_package(Boost 1.72 REQUIRED COMPONENTS ${REQUIRED_BOOST_COMPONENTS})
  include_directories(${Boost_INCLUDE_DIRS})
endif()

# >>> libarchive (for --ligand_archive)
option(UDP_WITH_LIBARCHIVE "Read ligands directly from .tar.gz/.zip/... archives" ON)
if(UDP_WITH_LIBARCHIVE)
  find_package(LibArchive)
  if(NOT LibArchive_FOUND)
    message(FATAL_ERROR
      "libarchive not found (needed for --ligand_archive). Install it "
      "(e.g. libarchive-dev / libarchive-devel), point CMake at it with "
      "-DLibArchive_INCLUDE_DIR=... -DLibArchive_LIBRARY=..., "
      "or configure with -DUDP_WITH_LIBARCHIVE=OFF.")
  endif()
endif()


# >>>>>> Dependencies End

# >>>>>> Libraries Definitions Begin

# Group boost dependencies
add_library(boost_deps INTERFACE)
target_link_libraries(
  boost_deps INTERFACE Boost::system Boost::thread Boost::serialization
  Boost::filesystem Boost::program_options Boost::timer)

add_library(
  lib OBJECT
  src/lib/affinity.cpp
  src/lib/cache.cpp
  src/lib/non_cache.cpp
  src/lib/conf_independent.cpp
  src/lib/coords.cpp
  src/lib/grid.cpp
  src/lib/szv_grid.cpp
  src/lib/model.cpp
  src/lib/mutate.cpp
  src/lib/parse_pdbqt.cpp
  src/lib/quasi_newton.cpp
  src/lib/quaternion.cpp
  src/lib/random.cpp
  src/lib/utils.cpp
  src/lib/vina.cpp
)
target_include_directories(lib PUBLIC src/lib src/cuda)
target_link_libraries(lib PUBLIC OpenMP::OpenMP_CXX)

if(UDP_WITH_LIBARCHIVE)
  # Separate target so only this file sees the libarchive include directory
  add_library(ligand_archive OBJECT src/lib/ligand_archive.cpp)
  target_include_directories(ligand_archive PUBLIC src/lib src/cuda)
  target_include_directories(ligand_archive PRIVATE ${LibArchive_INCLUDE_DIRS})
endif()

add_library(cuda OBJECT src/cuda/monte_carlo.cu src/cuda/precalculate.cu)
target_include_directories(cuda PUBLIC src/lib src/cuda)

# >>>>>> Libraries Definitions End

# >>>>>> Binaries Definitions Begin

# >>> Main binary (udp)
add_executable(${VINA_BIN_NAME} src/main/main.cpp)
# -rdynamic puts the symbol names in the dynamic table, so the backtrace printed on a fatal
# signal names functions instead of bare addresses
set_target_properties(${VINA_BIN_NAME} PROPERTIES ENABLE_EXPORTS TRUE)
target_link_libraries(${VINA_BIN_NAME} PRIVATE
  boost_deps cuda lib
  OpenMP::OpenMP_CXX
)
if(UDP_WITH_LIBARCHIVE)
  target_compile_definitions(${VINA_BIN_NAME} PRIVATE UDP_WITH_LIBARCHIVE)
  target_link_libraries(${VINA_BIN_NAME} PRIVATE ligand_archive ${LibArchive_LIBRARIES})
endif()
install(TARGETS ${VINA_BIN_NAME})

# For detecting CUDA memory size
target_include_directories(${VINA_BIN_NAME}
  PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})


# >>>>>> Binaries Definitions End


# >>>>>> Clang Format Begin

# Configure clang-format
file(
  GLOB_RECURSE
  sources
  CONFIGURE_DEPENDS
  src/*.cpp
  src/*.h
  src/*.cu
  src/*.cuh)
set(CLANG_FORMAT clang-format)
add_custom_target(
  clang-format
  COMMAND ${CLANG_FORMAT} -i ${sources}
  COMMENT "Running clang-format"
  VERBATIM)

# >>>>>> Clang Format End
