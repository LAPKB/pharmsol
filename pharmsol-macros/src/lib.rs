//! Procedural macros for [`pharmsol`](https://crates.io/crates/pharmsol).
//!
//! This crate is not intended to be used directly. Use the re-exports from the
//! `pharmsol` crate instead.

mod analysis;
mod bindings;
mod crate_path;
mod expand;
mod input;
mod kernel;
#[cfg(feature = "regions")]
mod source;
mod symbols;
mod validate;

use proc_macro::TokenStream;

use crate::input::{AnalyticalInput, OdeInput};

/// Implementation macro behind `pharmsol::ode!`. Call that instead: it forwards
/// `$crate` so the expansion resolves from any crate.
#[doc(hidden)]
#[proc_macro]
pub fn ode(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as OdeInput);

    match expand::ode::expand(input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Implementation macro behind `pharmsol::analytical!`. Call that instead: it
/// forwards `$crate` so the expansion resolves from any crate.
#[doc(hidden)]
#[proc_macro]
pub fn analytical(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as AnalyticalInput);

    match expand::analytical::expand(input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

#[cfg(feature = "regions")]
#[doc(hidden)]
#[proc_macro]
pub fn retained_ode(input: TokenStream) -> TokenStream {
    // A checked declaration generates both the native driver and its model
    // source. On unsupported Rust, expand the original tokens unchanged.
    let scoped = source::closed_scope(input.clone().into());
    match syn::parse2(scoped).and_then(source::expand) {
        Ok(tokens) => tokens.into(),
        Err(_) => ode(input),
    }
}

#[cfg(feature = "regions")]
#[doc(hidden)]
#[proc_macro]
pub fn retained_analytical(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as AnalyticalInput);
    let krate = input.krate.clone();
    let source = source::ordinary_analytical(&input).map(|text| {
        let labels = input
            .params
            .iter()
            .chain(&input.states)
            .map(ToString::to_string)
            .chain(input.outputs.iter().map(|o| o.name()))
            .chain(
                input
                    .routes
                    .iter()
                    .flat_map(|r| [r.input.name(), r.destination.to_string()]),
            );
        (text, quote::quote!(&[#(#labels),*]))
    });
    match (expand::analytical::expand(input), source) {
        (Ok(driver), Some((text, labels))) => quote::quote! {
            #krate::equation::Analytical::__analytical_with_source(|| (#driver, #text), #labels)
        }
        .into(),
        (Ok(driver), None) => driver.into(),
        (Err(error), _) => error.to_compile_error().into(),
    }
}
