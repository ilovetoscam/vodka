# FidelityFX frame-interpolation patches

`crates/larp-gpu/build.rs` compiles the passes `src/fgcar/swap.rs` puts in
place of AMD's from thirteen files of the
[FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
v2.4.0 (commit `7539ae8b6568ad29ed78a753404351daf3b5cca7`), with the
`fsr3-*.patch` files here applied in the order of `PATCHES` in `build.rs`.
The SDK's files are MIT-licensed by AMD and each carries the notice; none of
them is in this repository.

## Where the files come from

On the first build for a Windows target, `build.rs` fetches the files from
`raw.githubusercontent.com` at that commit with `curl` (`curl.exe` on a
Windows host, or the one `CURL` names), checks each against the blake3 in
`FILES` in `build.rs`, and keeps them, CRLF as the patches expect, in
`target/ffx-fg-v2.4.0/stock/`. Later builds use that copy, checked again.
The patched files go to `target/ffx-fg-v2.4.0/patched/`, which dxc compiles.

To build without network, give the files to the build first, either way:

- Run `tools\fetch-ffx.ps1` once while online. It fetches the files into
  `target/ffx-fg-v2.4.0/stock/` and checks their SHA-256; builds after it
  read them from there.
- Set `LARP_FFX_DIR` to a folder with the SDK's layout: a checkout of the SDK
  at that commit, or one `tools\fetch-ffx.ps1 -Dest <folder>` filled (to copy
  to a builder without network). The build then reads the files from there,
  checks them the same way, and never fetches.

Cargo's `--offline` and `--frozen` do not reach build scripts, so they do not
stop the fetch; `CARGO_NET_OFFLINE=true` in the environment does, and with
nothing cached it stops the build.

A file that does not match its hash, a fetch that fails, or a patch that does
not apply stops the build: there is no build without the fixes. A cached file
that does not match is reported, not fetched again; delete it.

The hashes are of the files as the SDK's repository has them (LF line
endings). To check them by hand, download one from the URL above and run
`b3sum <file>`, or compare `sha256sum <file>` (`Get-FileHash <file>` in
PowerShell) with the SHA-256 in the comment beside it in `FILES`. Files in
`stock/` that the build fetched are CRLF, so their hashes differ; the build
reads LF or CRLF.

## Changing a patch

A patch is the difference from the files as the patches before it in
`PATCHES` leave them, not from `stock/`: `fsr3-car-shadow.patch` changes
`ffx_frameinterpolation.h` as `fsr3-edge-fade.patch` left it. So change a
patch in a scratch repository that has those applied first. `patched/` is
written on every build, so work in `work/`; after one build, `stock/` is
filled:

```sh
cd target/ffx-fg-v2.4.0
rm -rf work && cp -r stock work && cd work
git init -q && git config core.autocrlf false
git add -A && git commit -qm stock
# Each patch before <name> in PATCHES, in that order:
git apply --whitespace=nowarn ../../../patches/fsr3-edge-fade.patch
git add -A && git commit -qm before
# The patch being changed (skip for a new one), then edit the files:
git apply --whitespace=nowarn ../../../patches/<name>.patch
# Its description, then the new difference:
{ sed -n '/^diff --git /q;p' ../../../patches/<name>.patch; git diff; } > ../new.patch
mv ../new.patch ../../../patches/<name>.patch
```

The next build applies every patch again, so a later patch that no longer
fits the changed one stops it; redo that one the same way. The applier is
byte-exact on the hunks' lines (the `diff`/`index`/`---`/`+++`/`@@` lines may
end either way, so `git diff`'s LF there is fine): the patches are CRLF
(`.gitattributes` keeps them as written). A hunk is looked for where its
header puts it, moved by as many lines as the hunk before it was, else at the
nearest place after that where all its lines match, as `git apply` does;
there is no fuzz.

Tested with dxc 1.8.2502.11 (Windows SDK 10.0.26100.0), whose builds are
byte for byte the DXIL tested in game; another dxc may emit other bytes.
