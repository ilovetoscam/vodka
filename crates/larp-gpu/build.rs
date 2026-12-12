//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.
//!
//! Compiles the frame-interpolation passes `src/fgcar/swap.rs` swaps in, from FidelityFX SDK
//! v2.4.0 sources with `patches/fsr3-*.patch` applied ([`sources`]; `patches/README.md`),
//! into `OUT_DIR`. The compiler is dxc: the
//! one `DXC` names, else on a Windows host the newest of the Windows Kits, else `dxc` on the
//! path; `dxil.dll` must be beside it so the output is signed, as drivers refuse unsigned DXIL.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build/patch.rs"]
mod patch;

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    // The target's, not the host's: a Windows build made on Linux names its dxc in DXC.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    passes();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        // Avoid MSVC 17.10+ constexpr std::mutex ABI break (0xc0000005 in MSVCP140.dll!_Mtx_lock
        // on machines with Visual C++ Redistributable < 14.40).
        .define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None)
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false);
    // The shim catches what its counts throw (`d3d12ma/shim.cpp`); without
    // `/EHsc` MSVC catches it but runs no destructor on the way, so a lock
    // taken by a guard stays taken. GCC and Clang unwind by default.
    // (LarpCity PR #5691.)
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc");
    }
    build.compile("larp_d3d12ma");
    // Keep MSVC's SEH in plain C, separate from the C++ shim's /EHsc.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
    {
        cc::Build::new().file("d3d12ma/seh_guard.c").compile("larp_seh_guard");
    }
    // MinGW needs libuuid.a for D3D12MA's IID_IUnknown (PR #356).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        println!("cargo:rustc-link-lib=uuid");
    }
}

/// The same search as `apps/larp/build.rs`.
fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// FidelityFX SDK v2.4.0, the commit the passes are built from.
const SDK: &str = "7539ae8b6568ad29ed78a753404351daf3b5cca7";

/// Every file the passes read (`dxc -P` lists them), in the SDK's layout, and its blake3 as
/// the SDK's repository has it (LF; the build checks only this). The SHA-256 of the same
/// bytes is beside it, to check by hand with `sha256sum` or `Get-FileHash`.
const FILES: [(&str, &str); 13] = [
    // sha256: 30b4f299e48eddaa64d9ad56c259fc13688fa5bc5735475c84d9ae10fd94907c
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_common_types.h",
        "5f57281bc64747b52dbfd20b80b2f9a55b87a9b9b009aece3f435060ef5eb294",
    ),
    // sha256: db3268fc71b7663ca4b51504998602dde9e91262385efbf81acdc9a790133a4d
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_core.h",
        "294589cbe3bcca068060616093573cb8e9c349df11f710b11482f4bd66e32535",
    ),
    // sha256: 2df061c94b04bb4dedb6931a9e8241c1aa94eae826c506a75851a7f72ea4f4e8
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_core_gpu_common.h",
        "56a0c89dabaf89047925b29f17eb1e616ef60a54cd4658f5fdae35d6ea8ca88c",
    ),
    // sha256: 1f7368a8cd327c87c6b8031cf8c2aa32a6c46bb39d8fadf151212dcfd5d61900
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_core_gpu_common_half.h",
        "10bcfca41d9051604a7b4a36b20570a7be3af67e7cb1f6c454366cb79c91b23a",
    ),
    // sha256: c14a6bcb12f40284412b54c584bc86d424e5231fc579211008bcda547c3d5d05
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_core_hlsl.h",
        "e1f01f4541fa8ce7cf643b97efd4a87c8bf1ab812ac26b1e54c70e4f101307ec",
    ),
    // sha256: 217281792d09b88ad122055a6361a9303ccbce22238172fa6b30df7978d38968
    (
        "Kits/FidelityFX/api/internal/gpu/ffx_core_portability.h",
        "bb9f8f115a80c1975ffa0d1ce9e476712fec141c5b2caa56d86c49752d9cd00a",
    ),
    // sha256: 720ae3c8ffd4ead803128d47f56c67e66fa0d926f271794ad4c8210cbf81b010
    (
        "Kits/FidelityFX/framegeneration/fsr3/include/gpu/frameinterpolation/ffx_frameinterpolation.h",
        "0d41f3c1144f3330734b987559be9278e02bcfe0fa00f82688b9fdf690bcc356",
    ),
    // sha256: b2c7644b206d538fbcac2e4f1b35b3af7fc75b63f3ac38b270070ffe12c1693b
    (
        "Kits/FidelityFX/framegeneration/fsr3/include/gpu/frameinterpolation/ffx_frameinterpolation_callbacks_hlsl.h",
        "6fde6b2e893cab5b922677774d8b836ea0bcd1aa8affe2aa1e6c262e6b113c7d",
    ),
    // sha256: 5779ae7b19938d820ce2beb25a1d47620d4f34c330de8ec6e8c1b30da96f2533
    (
        "Kits/FidelityFX/framegeneration/fsr3/include/gpu/frameinterpolation/ffx_frameinterpolation_common.h",
        "31b6f53c9570fe139e5cfc0b532179813f5325a5f389385836f81dbb4fc4fb92",
    ),
    // sha256: e156ca8598ef92fa6925bfa51932668a558692a3fe361117f3308ebe2ba87733
    (
        "Kits/FidelityFX/framegeneration/fsr3/include/gpu/frameinterpolation/ffx_frameinterpolation_disocclusion_mask.h",
        "75a9fa89ea0688447a01fd434048c99873c5aa9c424a93933b6d3a8f6dfaec6b",
    ),
    // sha256: f36b388fc733363fff0e0007d16ac69a9ee16eb3eb4357d9e68261208a0e2156
    (
        "Kits/FidelityFX/framegeneration/fsr3/include/gpu/frameinterpolation/ffx_frameinterpolation_resources.h",
        "9d15d2498293b34036c57d1267d72419719f37d865b8e76fc46f7d8378f97ae6",
    ),
    // sha256: f3d4fb828e41acde4231b2e84a82598c1b0478cfec9eeb246cc29c77ef7dd60c
    (
        "Kits/FidelityFX/framegeneration/fsr3/internal/shaders/ffx_frameinterpolation_disocclusion_mask_pass.hlsl",
        "d6b7bf4ef8b8bed16cc41633a2080ba57bb44cba615bb435a6090c1fee82c9a7",
    ),
    // sha256: cb6dfea9d25e8261b8599b0cbeefe1ab82625d7219d81b14955c34c57ebe324a
    (
        "Kits/FidelityFX/framegeneration/fsr3/internal/shaders/ffx_frameinterpolation_pass.hlsl",
        "e6ee905289692b0890d14cd5552d954d53dc401c2c071dd2ad010f238cf7e8d1",
    ),
];

/// `patches/<name>.patch`, applied in this order.
const PATCHES: &[&str] = &["fsr3-edge-fade", "fsr3-car-disocclusion", "fsr3-car-shadow"];

/// The folder of the patched sources: the SDK's files, checked against [`FILES`], with
/// [`PATCHES`] applied, in `target/ffx-fg-v2.4.0/patched`. The files are read from
/// `LARP_FFX_DIR` when it is set (an SDK checkout, or a folder `tools/fetch-ffx.ps1` filled),
/// which never touches the network; else from `target/ffx-fg-v2.4.0/stock`, fetched with curl
/// when missing. Anything that fails stops the build: there is no build without the fixes.
fn sources() -> PathBuf {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let patches = repo.join("patches");
    let root = repo.join("target").join("ffx-fg-v2.4.0");
    println!("cargo:rerun-if-changed={}", patches.display());
    for name in ["LARP_FFX_DIR", "CURL", "CARGO_NET_OFFLINE"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let given = std::env::var_os("LARP_FFX_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let stock = match &given {
        Some(dir) => {
            for (path, _) in FILES {
                println!("cargo:rerun-if-changed={}", dir.join(path).display());
            }
            dir.clone()
        }
        None => {
            let stock = root.join("stock");
            fetch(&stock);
            stock
        }
    };
    let fix = if given.is_some() {
        "LARP_FFX_DIR must hold FidelityFX SDK v2.4.0's files"
    } else {
        "delete it to fetch it again"
    };
    let mut files: Vec<(&str, Vec<u8>)> = FILES
        .iter()
        .map(|&(path, hash)| {
            let from = stock.join(path);
            let bytes = std::fs::read(&from).unwrap_or_else(|e| {
                panic!(
                    "{}: {e} (LARP_FFX_DIR: an SDK checkout at {SDK})",
                    from.display()
                )
            });
            let lf = lf(&bytes);
            let actual = blake3::hash(&lf).to_hex();
            assert!(
                actual.as_str() == hash,
                "{}: blake3 {actual}, expected {hash} (FidelityFX SDK v2.4.0); {fix}",
                from.display()
            );
            (path, crlf(&lf))
        })
        .collect();
    for name in PATCHES {
        let from = patches.join(format!("{name}.patch"));
        let text = std::fs::read(&from).unwrap_or_else(|e| panic!("{}: {e}", from.display()));
        let changes = patch::parse(&text).unwrap_or_else(|e| panic!("{name}.patch: {e}"));
        for change in changes {
            let Some((_, bytes)) = files.iter_mut().find(|(path, _)| *path == change.path) else {
                panic!("{name}.patch: {} is not one of the sources", change.path);
            };
            *bytes = change
                .apply(bytes)
                .unwrap_or_else(|e| panic!("{name}.patch, {}: {e}", change.path));
        }
    }
    let patched = root.join("patched");
    for (path, bytes) in &files {
        write(&patched.join(path), bytes);
    }
    patched
}

/// Downloads the files missing from `stock`, from the SDK's repository on GitHub, with one
/// curl: the one `CURL` names, else `curl.exe` on a Windows host, else `curl` on the path.
/// They are checked, then put in place as CRLF, as a Windows checkout of the SDK has them
/// and the patches expect.
///
/// Cargo's `--offline` and `--frozen` do not reach build scripts; only `CARGO_NET_OFFLINE` in
/// the environment does. An offline builder sets `LARP_FFX_DIR`, or has `stock` filled first.
fn fetch(stock: &Path) {
    let missing: Vec<&str> = FILES
        .iter()
        .map(|&(path, _)| path)
        .filter(|path| !stock.join(path).is_file())
        .collect();
    if missing.is_empty() {
        return;
    }
    let offline = std::env::var("CARGO_NET_OFFLINE").is_ok_and(|v| v == "true" || v == "1");
    assert!(
        !offline,
        "CARGO_NET_OFFLINE is set and {} FidelityFX SDK v2.4.0 files ({SDK}) are not in {}: \
         build once online, run tools/fetch-ffx.ps1, or name an SDK checkout in LARP_FFX_DIR",
        missing.len(),
        stock.display()
    );
    let curl = std::env::var_os("CURL")
        .filter(|c| !c.is_empty())
        .map_or_else(
            || PathBuf::from(if cfg!(windows) { "curl.exe" } else { "curl" }),
            PathBuf::from,
        );
    let part = |path: &str| stock.join(format!("{path}.{}.part", std::process::id()));
    let mut command = Command::new(&curl);
    command.args(["-fsSL", "--retry", "3", "--create-dirs"]);
    for path in &missing {
        command.arg("-o").arg(part(path));
        command.arg(format!(
            "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/{SDK}/{path}"
        ));
    }
    let run = command.output().unwrap_or_else(|e| {
        panic!(
            "curl ({}) did not start: {e}; name it in CURL",
            curl.display()
        )
    });
    let cleanup = || {
        missing
            .iter()
            .for_each(|path| _ = std::fs::remove_file(part(path)))
    };
    if !run.status.success() {
        cleanup();
        panic!(
            "curl ({}) could not fetch FidelityFX SDK v2.4.0 ({}): {}; without network, name an \
             SDK checkout at {SDK} in LARP_FFX_DIR",
            curl.display(),
            run.status,
            String::from_utf8_lossy(&run.stderr).trim()
        );
    }
    for path in &missing {
        let from = part(path);
        let bytes = std::fs::read(&from).unwrap_or_else(|e| panic!("{}: {e}", from.display()));
        let lf = lf(&bytes);
        let hash = FILES.iter().find(|&&(p, _)| p == *path).unwrap().1;
        let actual = blake3::hash(&lf).to_hex();
        if actual.as_str() != hash {
            cleanup();
            panic!("{path}: fetched with blake3 {actual}, expected {hash}");
        }
        write(&stock.join(path), &crlf(&lf));
        _ = std::fs::remove_file(&from);
    }
}

/// `bytes` with CRLF as LF: the SDK's repository has its files with LF.
fn lf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if !(b == b'\r' && bytes.get(i + 1) == Some(&b'\n')) {
            out.push(b);
        }
    }
    out
}

/// LF as CRLF.
fn crlf(lf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(lf.len() + lf.len() / 32);
    for &b in lf {
        if b == b'\n' {
            out.push(b'\r');
        }
        out.push(b);
    }
    out
}

/// Writes `to` unless it already holds `bytes`; through a `.part` file and a rename, so a
/// build running beside this one never reads half a file. Builds with different target
/// folders share `to` and can both write it; when the rename fails (on Windows, while the
/// other build has `to` open), `to` counts as written if it already holds `bytes`.
fn write(to: &Path, bytes: &[u8]) {
    let holds = || std::fs::read(to).is_ok_and(|old| old == bytes);
    if holds() {
        return;
    }
    let part = to.with_file_name(format!(
        "{}.{}.part",
        to.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    let done = std::fs::create_dir_all(to.parent().unwrap())
        .and_then(|()| std::fs::write(&part, bytes))
        .and_then(|()| std::fs::rename(&part, to));
    if let Err(e) = done {
        _ = std::fs::remove_file(&part);
        assert!(holds(), "{}: {e}", to.display());
    }
}

/// Output, shader (`ffx_frameinterpolation_<shader>.hlsl`), extra define.
const PASSES: [(&str, &str, Option<&str>); 4] = [
    ("disocclusion.dxil", "disocclusion_mask_pass", None),
    (
        "disocclusion-inverted.dxil",
        "disocclusion_mask_pass",
        Some("FFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH=1"),
    ),
    ("interpolation.dxil", "pass", None),
    (
        "interpolation-no-edge.dxil",
        "pass",
        Some("LARP_NO_EDGE_FADE=1"),
    ),
];

fn passes() {
    let fsr3 = sources().join("Kits/FidelityFX/framegeneration/fsr3");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-env-changed=DXC");
    let compiler = dxc();
    let failed: Vec<String> = std::thread::scope(|scope| {
        let jobs: Vec<_> = PASSES
            .iter()
            .map(|&(name, shader, define)| {
                let (fsr3, to, compiler) = (&fsr3, out.join(name), &compiler);
                scope.spawn(move || {
                    compile(compiler, fsr3, shader, define, &to).map_err(|e| format!("{name}: {e}"))
                })
            })
            .collect();
        jobs.into_iter()
            .filter_map(|job| job.join().unwrap().err())
            .collect()
    });
    assert!(
        failed.is_empty(),
        "frame-interpolation passes:\n{}",
        failed.join("\n")
    );
}

fn compile(
    dxc: &Path,
    fsr3: &Path,
    shader: &str,
    define: Option<&str>,
    to: &Path,
) -> Result<(), String> {
    let compiler = if dxc.is_relative() && dxc.components().count() > 1 {
        std::env::current_dir().map_err(|e| e.to_string())?.join(dxc)
    } else {
        dxc.to_owned()
    };
    let mut command = Command::new(compiler);
    command.args([
        "-nologo",
        "-T",
        "cs_6_2",
        "-E",
        "CS",
        "-O3",
        "-HV",
        "2018",
        "-Qstrip_rootsignature",
    ]);
    command.args(["-DFFX_GPU=1", "-DFFX_HLSL=1", "-DFFX_HALF=0"]);
    if let Some(define) = define {
        command.arg(format!("-D{define}"));
    }
    // Keep nested SDK includes below the Windows DXC path limit. Cargo
    // provides an absolute OUT_DIR. Resolve relative DXC paths before
    // changing the child working directory, preserving bare PATH lookups.
    command.current_dir(fsr3);
    let run = command
        .arg("-I")
        .arg("include/gpu")
        .arg("-Fo")
        .arg(to)
        .arg(format!("internal/shaders/ffx_frameinterpolation_{shader}.hlsl"))
        .output()
        .map_err(|e| {
            format!(
                "dxc ({}) did not start: {e}; name the compiler in DXC",
                dxc.display()
            )
        })?;
    if !run.status.success() {
        return Err(String::from_utf8_lossy(&run.stderr).into_owned());
    }
    let bytes = std::fs::read(to).map_err(|e| format!("{}: {e}", to.display()))?;
    if bytes.get(..4) != Some(b"DXBC") {
        return Err("not a DXBC container".into());
    }
    if bytes[4..20].iter().all(|&b| b == 0) {
        return Err(format!(
            "unsigned (zero checksum): no dxil.dll (libdxil.so on Linux) beside {}",
            dxc.display()
        ));
    }
    Ok(())
}
