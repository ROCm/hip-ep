##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_executable(hip-loom-prepare CommandCompile.cpp HostLaunchExport.cpp DispatchBindings.cpp)
target_compile_features(hip-loom-prepare PRIVATE cxx_std_17)
target_link_libraries(hip-loom-prepare PRIVATE
  loom::binding::c::loomc
  loom::binding::c::interop
  loom::binding::c::target::amdgpu::amdgpu
  loom::binding::c::target::cmd::cmd
  loom::ir
  loom::ops::callable_effects
  loom::ops::func
  loom::ops::index
  loom::ops::scf
  loom::pass::value_facts
  loom::runtime::command::program)

set_target_properties(hip-loom-prepare PROPERTIES
  INSTALL_RPATH "$ORIGIN/../lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
