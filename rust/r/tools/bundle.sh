#!/bin/sh
set -eu

R_PKG_DIR=$(cd "$(dirname "$0")/.." && pwd)
RUST_DIR=$(cd "$R_PKG_DIR/.." && pwd)
CRATE_DIR="$R_PKG_DIR/src/rust"

rm -rf "$CRATE_DIR/core" "$CRATE_DIR/vendor" "$CRATE_DIR/vendor.tar.xz" "$CRATE_DIR/.cargo"
mkdir -p "$CRATE_DIR/core"
cp -R "$RUST_DIR/core/Cargo.toml" "$RUST_DIR/core/src" "$CRATE_DIR/core/"
rm -rf "$CRATE_DIR/core/target"

mkdir -p "$CRATE_DIR/.cargo"
(
  cd "$CRATE_DIR"
  cargo vendor --locked vendor >/dev/null 2>&1 || cargo vendor vendor >/dev/null
  COPYFILE_DISABLE=1 tar -cJf vendor.tar.xz vendor
  rm -rf vendor
)
printf '%s\n' '[source.crates-io]' 'replace-with = "vendored-sources"' '' '[source.vendored-sources]' 'directory = "vendor"' > "$CRATE_DIR/.cargo/config.toml"
