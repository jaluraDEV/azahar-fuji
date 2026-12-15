// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Ensures CMake links `azahar_fuji_native` with `clang++` (handling ThinLTO C++ archives and
// transitive C++ linker flags) while pulling `@main` from `libfuji_swift.a` via `-force_load`.
namespace FujiInternal {
void LinkAnchor() {}
} // namespace FujiInternal
