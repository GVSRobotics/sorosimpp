# The core library, its headers and a CMake package, for
# find_package(sorosimpp CONFIG) and sorosimpp::sorosimpp in another project.
# Coal installs itself alongside. The viewer and the mesh loader are not
# installed: they serve the programs of this repository.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS sorosimpp EXPORT sorosimppTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/sorosimpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp"
  PATTERN "MeshLoader.hpp" EXCLUDE
  PATTERN "HurdfVisuals.hpp" EXCLUDE
  PATTERN "Camera.hpp" EXCLUDE
  PATTERN "MeshBuilder.hpp" EXCLUDE
  PATTERN "Shader.hpp" EXCLUDE
  PATTERN "Viewer*.hpp" EXCLUDE)
install(EXPORT sorosimppTargets NAMESPACE sorosimpp::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sorosimpp)

set(SOROSIMPP_WITH_OPENMP ${OpenMP_CXX_FOUND})
configure_package_config_file(cmake/sorosimppConfig.cmake.in
  ${PROJECT_BINARY_DIR}/sorosimppConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sorosimpp)
write_basic_package_version_file(${PROJECT_BINARY_DIR}/sorosimppConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES
  ${PROJECT_BINARY_DIR}/sorosimppConfig.cmake
  ${PROJECT_BINARY_DIR}/sorosimppConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sorosimpp)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/sorosimpp)
