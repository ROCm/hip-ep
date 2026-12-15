find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME HipToXIRContractTests
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_conversion.py"
          "$<TARGET_FILE:hip-to-xir-opt>"
)
set_tests_properties(HipToXIRContractTests PROPERTIES TIMEOUT 180)

add_executable(hip-xir-export-request-test test_export_request.cpp)
target_compile_features(hip-xir-export-request-test PRIVATE cxx_std_17)
target_include_directories(hip-xir-export-request-test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
add_test(NAME HipXirExportRequestTests COMMAND hip-xir-export-request-test)

find_package(Threads REQUIRED)
add_executable(hip-xir-export-initializers-test test_export_initializers.cpp)
target_compile_features(hip-xir-export-initializers-test PRIVATE cxx_std_17)
target_include_directories(hip-xir-export-initializers-test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_link_libraries(hip-xir-export-initializers-test PRIVATE Threads::Threads)
add_test(NAME HipXirExportInitializersTests COMMAND hip-xir-export-initializers-test)
set_tests_properties(HipXirExportInitializersTests PROPERTIES TIMEOUT 30)

if(TARGET LibHipCompiler)
  add_executable(hip-xir-export-pipeline-test export_pipeline_driver.cpp)
  target_link_libraries(hip-xir-export-pipeline-test PRIVATE LibHipCompiler)
  hip_link_rocmlir_closure(hip-xir-export-pipeline-test)
  add_test(NAME HipXirExportPipelineTests
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_export_pipeline.py"
      "$<TARGET_FILE:hip-xir-export-pipeline-test>" "$<TARGET_FILE:hip-to-xir-opt>")
  set_tests_properties(HipXirExportPipelineTests PROPERTIES TIMEOUT 180)
endif()

if(TARGET hip-onnx-runner)
  add_test(NAME HipXirExportCliTests
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_runner_export.py"
      "$<TARGET_FILE:hip-onnx-runner>" cli)
  if(TARGET "${morphizen_ONNXRUNTIME_MORPHIZEN_EP_TARGET}")
    add_test(NAME HipXirExportOnnxTests
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_runner_export.py"
        "$<TARGET_FILE:hip-onnx-runner>" onnx
        "$<TARGET_FILE:${morphizen_ONNXRUNTIME_MORPHIZEN_EP_TARGET}>"
        "$<TARGET_FILE:hip-to-xir-opt>")
    set_tests_properties(HipXirExportOnnxTests PROPERTIES
      TIMEOUT 420 SKIP_RETURN_CODE 77)
  endif()
endif()
