#!/usr/bin/env bash
# Cross-compile macOS (apple-darwin) binaries on Linux with cargo-zigbuild.
#
# zig >= 0.13 ships no macOS framework stubs and cargo-zigbuild (>= 0.25)
# does not provide libobjc.tbd, so linking the wgpu/Metal binaries fails
# with "unable to find framework 'Metal'" / "library 'objc'". The minimal
# hand-generated .tbd stubs under ci/macos-stubs/ (symbol lists harvested
# from the objects' undefined symbols, install-names pointing at the real
# system libraries) fill the gap; dyld resolves them against the genuine
# /usr/lib/libobjc.A.dylib and system frameworks at runtime on macOS.
#
# Why: GitHub-hosted macOS runners are frequently unavailable for 15+ min
# ("job was not acquired by Runner of type hosted"), which stalls releases.
# Linux runners are acquired immediately and build both darwin targets.
#
# Requirements (CI installs these): zig 0.14.1, cargo-zigbuild 0.25.1,
# rustup targets aarch64-apple-darwin + x86_64-apple-darwin.
# Regenerate stubs when dependencies change: harvest undefined symbols
# with llvm-nm -u over target/<triple>/release/build/*/*/out/*.rlib and
# rebuild the .tbd export lists (libobjc = _objc*/_class_*/_sel_*/
# _protocol_*/_object_* symbols; frameworks by _MTL/_CF/_NS prefix).
set -euo pipefail

export SDKROOT="$PWD/ci/macos-stubs"
DEPS="$HOME/.cache/cargo-zigbuild/0.25.1/deps"
mkdir -p "$DEPS" "$SDKROOT$(dirname "$DEPS")" "$SDKROOT$SDKROOT"
cp "$SDKROOT/usr/lib/"*.tbd "$DEPS"/ 2>/dev/null || true
# zig prepends SDKROOT to every -L search path (including absolute ones);
# mirror the cargo-zigbuild deps dir and the SDKROOT itself through those
# prefixed paths so library lookups resolve to the real files.
ln -sfn "$DEPS" "$SDKROOT$DEPS"
ln -sfn "$SDKROOT" "$SDKROOT$SDKROOT"

exec cargo zigbuild "$@"
