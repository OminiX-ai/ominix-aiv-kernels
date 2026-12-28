cmake_minimum_required(VERSION 3.16)
project(ominix_aiv_kernels LANGUAGES C CXX)

option(OMINIX_AIV_REBUILD_ELF "Rebuild dav-c220-vec ELF with CANN ccec during build" OFF)
option(OMINIX_AIV_BUILD_TESTS "Build Ascend 910B C++ hardware verification test" OFF)

if(OMINIX_AIV_REBUILD_ELF)
    add_custom_target(ominix_aiv_rebuild_elf
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_elf.sh"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Compiling unified Ascend C dav-c220-vec AIV kernel ELF"
    )
endif()

add_library(ominix_aiv STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/c/ominix_aiv_runtime.c"
)
add_library(OminiX::aiv_kernels ALIAS ominix_aiv)

set_target_properties(ominix_aiv PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(ominix_aiv PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ominix_aiv PUBLIC dl pthread)

if(OMINIX_AIV_REBUILD_ELF)
    add_dependencies(ominix_aiv ominix_aiv_rebuild_elf)
endif()

if(OMINIX_AIV_BUILD_TESTS)
    add_executable(ominix_aiv_test_c "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_aiv_c.cpp")
    set_target_properties(ominix_aiv_test_c PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_link_libraries(ominix_aiv_test_c PRIVATE ominix_aiv)

    add_executable(ominix_aiv_test_device_cache tests/test_device_cache.cpp)
    set_target_properties(ominix_aiv_test_device_cache PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
    target_link_libraries(ominix_aiv_test_device_cache PRIVATE ominix_aiv)
endif()
