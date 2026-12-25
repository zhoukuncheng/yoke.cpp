$ErrorActionPreference = "Stop"

# Auto-detect g++ from PATH or common Windows toolchains (Scoop / MSYS2 / WinLibs)
$gppCmd = Get-Command g++.exe -ErrorAction SilentlyContinue
if ($gppCmd) {
    $gpp = $gppCmd.Source
} else {
    $candidates = @(
        "$env:USERPROFILE\scoop\apps\gcc\current\bin\g++.exe",
        "C:\msys64\ucrt64\bin\g++.exe",
        "C:\msys64\mingw64\bin\g++.exe"
    )
    $gpp = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $gpp) {
    throw "g++.exe not found. Install MinGW-w64 GCC (e.g. 'scoop install gcc') or build with CMake."
}

New-Item -ItemType Directory -Force -Path "$PSScriptRoot\build" | Out-Null
& $gpp -std=c++17 -O3 -mavx2 -mfma -fopenmp -Wall -Wextra -Wno-unused-parameter `
    -I"$PSScriptRoot\src" "$PSScriptRoot\src\main.cpp" `
    -o "$PSScriptRoot\build\yoke.exe" -lpsapi -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $gpp -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter `
    -I"$PSScriptRoot\src" "$PSScriptRoot\tests\test_unit.cpp" `
    -o "$PSScriptRoot\build\yoke_tests.exe" -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built yoke.exe and yoke_tests.exe successfully!"
