find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME HipToXIRContractTests
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_conversion.py"
          "$<TARGET_FILE:hip-to-xir-opt>"
)
set_tests_properties(HipToXIRContractTests PROPERTIES TIMEOUT 180)
