fn main() {
    #[cfg(feature = "regions")]
    {
        println!("cargo:rerun-if-changed=src/regions/round.c");
        let mpfr = pkg_config::Config::new()
            .cargo_metadata(false)
            .atleast_version("4.1")
            .probe("mpfr")
            .expect("pharmsol regions needs MPFR >= 4.1 and pkg-config");
        let gmp = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("gmp")
            .expect("pharmsol regions needs the GMP development headers");
        cc::Build::new()
            .includes(mpfr.include_paths)
            .includes(gmp.include_paths)
            .file("src/regions/round.c")
            .compile("pharmsol_round");
        pkg_config::probe_library("mpfr").unwrap();
        pkg_config::probe_library("gmp").unwrap();
    }
}
