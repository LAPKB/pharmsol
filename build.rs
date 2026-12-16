fn main() {
    #[cfg(feature = "regions")]
    build_regions();
}

#[cfg(feature = "regions")]
fn build_regions() {
    println!("cargo:rerun-if-changed=src/regions/round.c");
    let mut shim = cc::Build::new();
    shim.std("c11").file("src/regions/round.c");

    // Select the native package manager for the target, including cross builds.
    // Emit dependencies after the C shim so static linkers see references first.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        for key in ["VCPKG_ROOT", "VCPKGRS_TRIPLET", "VCPKGRS_DYNAMIC"] {
            println!("cargo:rerun-if-env-changed={key}");
        }
        let mpfr = vcpkg::Config::new()
            .cargo_metadata(false)
            .find_package("mpfr")
            .expect("pharmsol regions on MSVC needs MPFR and GMP from vcpkg (see REGIONS.md)");
        shim.includes(mpfr.include_paths).compile("pharmsol_round");
        for line in mpfr.cargo_metadata {
            println!("{line}");
        }
    } else {
        let mpfr = pkg_config::Config::new()
            .cargo_metadata(false)
            .atleast_version("4.1")
            .probe("mpfr")
            .expect("pharmsol regions needs MPFR >= 4.1 and pkg-config");
        let gmp = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("gmp")
            .expect("pharmsol regions needs the GMP development headers");
        shim.includes(mpfr.include_paths)
            .includes(gmp.include_paths)
            .compile("pharmsol_round");
        pkg_config::probe_library("mpfr").unwrap();
        pkg_config::probe_library("gmp").unwrap();
    }
}
