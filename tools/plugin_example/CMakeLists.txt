# SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Stand-alone build of the example plugin (not part of the Lichii build):
#   cmake -S tools/plugin_example -B build-plugin-example && cmake --build build-plugin-example
cmake_minimum_required(VERSION 3.16)
project(lichii_example_plugin C)

add_library(example_plugin SHARED example_plugin.c)
target_include_directories(example_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
set_target_properties(example_plugin PROPERTIES C_STANDARD 99 C_VISIBILITY_PRESET hidden)
