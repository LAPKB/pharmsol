//! Token generation for the ODE and analytical macros.

pub(crate) mod analytical;
pub(crate) mod ode;

use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::Ident;

fn covariate_metadata(covariates: &[Ident]) -> TokenStream2 {
    if covariates.is_empty() {
        quote! {}
    } else {
        quote! {
            .covariates([#(::pharmsol::equation::Covariate::continuous(::core::stringify!(#covariates))),*])
        }
    }
}

fn empty_route_map() -> TokenStream2 {
    quote! { |_, _, _| ::std::collections::HashMap::new() }
}

fn empty_init() -> TokenStream2 {
    quote! { |_, _, _, _| {} }
}
