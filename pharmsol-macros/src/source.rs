//! Optional single-source declaration. Only operations with an explicit
//! meaning in both scalar languages are admitted. Do not stringify Rust
//! and guess what a callback or a dynamically chosen state might mean.
use crate::{
    analysis::{closure_param_names, ClosureBodyUsage},
    input::{ode_rhs_input, AnalyticalInput, OdeInput},
    symbols::{OdeRouteDecl, OdeRouteKind, RoutePropertyEntry, SymbolicIndex},
};
use proc_macro2::{Group, Span, TokenStream, TokenTree};
use quote::quote;
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    parse::Parser,
    punctuated::Punctuated,
    visit::Visit,
    visit_mut::{self, VisitMut},
    BinOp, Error, Expr, ExprClosure, Lit, Pat, Result, Stmt, Token, UnOp,
};

// Equations form a closed namespace. A wrapper macro can introduce
// declarations and uses from different expansion contexts. The DSL
// binds by name, so assign exactly one context to all local symbols
// before native expansion too. Keep the forwarding crate path intact.
pub(crate) fn closed_scope(tokens: TokenStream) -> TokenStream {
    let mut it = tokens.into_iter().peekable();
    let mut head = TokenStream::new();
    if matches!(it.peek(),Some(TokenTree::Punct(x)) if x.as_char()=='@') {
        head.extend(it.by_ref().take(3));
    }
    fn scope(t: TokenTree) -> TokenTree {
        match t {
            TokenTree::Group(g) => {
                let mut out =
                    Group::new(g.delimiter(), g.stream().into_iter().map(scope).collect());
                out.set_span(g.span());
                TokenTree::Group(out)
            }
            TokenTree::Ident(mut name) => {
                name.set_span(name.span().resolved_at(Span::mixed_site()));
                TokenTree::Ident(name)
            }
            // A method on an unsuffixed float may resolve to an
            // in-scope trait before numeric fallback. Pin the primitive
            // type, including literals in a lag! token stream.
            TokenTree::Literal(lit) => {
                if let Ok(Lit::Float(f)) =
                    syn::parse2::<Lit>(TokenTree::Literal(lit.clone()).into())
                {
                    if f.suffix().is_empty() {
                        if let Ok(v) = f.base10_parse::<f64>() {
                            if v.is_finite() {
                                // Keep a decimal point or exponent so
                                // syn still classifies 2.0 as LitFloat.
                                let canonical = format!("{v:?}f64");
                                let out = syn::LitFloat::new(&canonical, lit.span());
                                return TokenTree::Literal(out.token());
                            }
                        }
                    }
                }
                TokenTree::Literal(lit)
            }
            v => v,
        }
    }
    head.extend(it.map(scope));
    head
}

// proc_macro can drop invisible group precedence when tokens are
// returned to Rust. Preserve it for arithmetic. A symbol or label
// remains a symbol for the native route and index rewriters.
struct Parenthesize;
impl VisitMut for Parenthesize {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if matches!(e, Expr::Index(_) | Expr::Call(_)) {
            return;
        }
        visit_mut::visit_expr_mut(self, e);
        if let Expr::Group(g) = e {
            *e = Expr::Paren(syn::ExprParen {
                attrs: vec![],
                paren_token: Default::default(),
                expr: g.expr.clone(),
            });
        }
    }
}

pub(crate) fn expand(mut input: OdeInput) -> Result<TokenStream> {
    let source = lower(&input)?;
    for c in [
        Some(&mut input.diffeq),
        Some(&mut input.out),
        input.init.as_mut(),
    ]
    .into_iter()
    .flatten()
    {
        Parenthesize.visit_expr_mut(&mut c.body);
    }
    if let Some(c) = input.lag.as_mut() {
        let call = lag_invocation(&c.body)?;
        let entries = Punctuated::<RoutePropertyEntry, Token![,]>::parse_terminated
            .parse2(call.tokens.clone())?;
        let native = entries.into_iter().map(|mut entry| {
            Parenthesize.visit_expr_mut(&mut entry.value);
            let k = entry.route;
            let v = entry.value;
            quote!(#k=>#v)
        });
        *c.body = syn::parse_quote!({
            lag! {#(#native),*}
        });
    }
    let krate = input.krate.clone();
    let jump = split_boluses(&mut input)?;
    let native = crate::expand::ode::expand_model(input, true)?;
    Ok(quote! { #krate::equation::ODE::__ode_with_source(|| (#native, #source), #jump) })
}

// The DSL has already checked that each bolus occurs once, as a positive
// additive term with state-independent multiplicative factors. Keep that
// term out of the continuous flow and evaluate it directly at delivery.
fn split_boluses(input: &mut OdeInput) -> Result<TokenStream> {
    let count = input
        .routes
        .iter()
        .filter(|r| r.kind == OdeRouteKind::Bolus)
        .count();
    if count == 0 {
        return Ok(quote!(::core::option::Option::None));
    }
    let mut jump = input.diffeq.clone();
    let (Expr::Block(flow), Expr::Block(dose)) = (&mut *input.diffeq.body, &mut *jump.body) else {
        unreachable!("validated equation blocks");
    };
    let mut found = 0;
    for (a, b) in flow.block.stmts.iter_mut().zip(&mut dose.block.stmts) {
        if let (Stmt::Expr(Expr::Assign(x), _), Stmt::Expr(Expr::Assign(y), _)) = (a, b) {
            let mut terms = Vec::new();
            take_boluses(&mut x.right, &mut terms)?;
            found += terms.len();
            y.right = syn::parse_quote!(0.0_f64 #(+ (#terms))*);
        }
    }
    if found != count {
        return Err(Error::new_spanned(
            &input.diffeq,
            "could not isolate every bolus term",
        ));
    }
    prune(&mut input.diffeq);
    prune(&mut jump);
    let bindings = crate::symbols::ode_route_input_bindings(&input.routes);
    let native = crate::expand::ode::expand_diffeq(input, &jump, &bindings)?;
    let native = crate::crate_path::rewrite_crate_paths(native, &input.krate);
    Ok(quote!(::core::option::Option::Some(#native)))
}

fn take_boluses(e: &mut Expr, terms: &mut Vec<Expr>) -> Result<()> {
    fn input(e: &Expr) -> Result<Option<&Expr>> {
        match e {
            Expr::Paren(p) => input(&p.expr),
            Expr::Binary(x) if matches!(x.op, BinOp::Mul(_)) => {
                Ok(input(&x.left)?.or(input(&x.right)?))
            }
            _ if matches!(ode_rhs_input(e)?, Some((OdeRouteKind::Bolus, _))) => Ok(Some(e)),
            _ => Ok(None),
        }
    }
    match e {
        Expr::Paren(p) => take_boluses(&mut p.expr, terms)?,
        Expr::Binary(x) if matches!(x.op, BinOp::Add(_) | BinOp::Sub(_)) => {
            take_boluses(&mut x.left, terms)?;
            if matches!(x.op, BinOp::Add(_)) {
                take_boluses(&mut x.right, terms)?;
            }
        }
        _ => {
            if let Some(b) = input(e)? {
                // Different inputs can share a destination. Ignore an inactive
                // input even if its scale is undefined at this delivery time.
                terms.push(syn::parse_quote!(if #b == 0.0_f64 { 0.0_f64 } else { #e }));
                *e = syn::parse_quote!(0.0_f64);
            }
        }
    }
    Ok(())
}

// The checked locals are pure, immutable scalars. Keep the dependencies
// of each half separately, including chains of local bindings.
fn prune(c: &mut ExprClosure) {
    let Expr::Block(b) = c.body.as_mut() else {
        unreachable!()
    };
    let mut used = ClosureBodyUsage::default();
    b.block.stmts.reverse();
    b.block.stmts.retain(|stmt| {
        if let Stmt::Local(l) = stmt {
            if matches!(&l.pat, Pat::Ident(p) if !used.uses(&p.ident)) {
                return false;
            }
        }
        used.visit_stmt(stmt);
        true
    });
    b.block.stmts.reverse();
    for arg in &mut c.inputs {
        if matches!(arg, Pat::Ident(p) if !used.uses(&p.ident)) {
            *arg = syn::parse_quote!(_);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    Init,
    Field,
    Output,
    Lag,
}

struct Scope<'a> {
    input: &'a Declaration<'a>,
    section: Section,
    names: BTreeMap<String, String>,
    state: Option<String>,
    write: Option<String>,
}

fn name(expr: &Expr) -> Option<String> {
    if let Expr::Path(p) = expr {
        if p.qself.is_none() {
            return Some(p.path.get_ident()?.to_string());
        }
    }
    None
}
fn slot(expr: &Expr, base: Option<&str>) -> Result<String> {
    if let Expr::Index(v) = expr {
        if base.is_some() && name(&v.expr).as_deref() == base {
            let k = &v.index;
            return Ok(syn::parse2::<SymbolicIndex>(quote!(#k))?.name());
        }
    }
    Err(Error::new_spanned(
        expr,
        "expected a statically labeled index in the declared array",
    ))
}

#[derive(Default)]
struct Attributes(Option<Error>);
impl<'a> Visit<'a> for Attributes {
    fn visit_attribute(&mut self, attr: &'a syn::Attribute) {
        self.0 = Some(Error::new_spanned(
            attr,
            "conditional or annotated code cannot define both models",
        ));
    }
}
impl<'a> Scope<'a> {
    fn new(input: &'a Declaration<'a>, c: &ExprClosure, section: Section) -> Result<Self> {
        let mut attrs = Attributes::default();
        attrs.visit_expr_closure(c);
        if let Some(e) = attrs.0 {
            return Err(e);
        }
        if c.inputs
            .iter()
            .any(|p| !matches!(p,Pat::Wild(_)) && !matches!(p,Pat::Ident(x) if x.by_ref.is_none() && x.subpat.is_none() && x.mutability.is_none()))
        {
            return Err(Error::new_spanned(
                c,
                "use ordinary named closure arguments",
            ));
        }
        let args = closure_param_names(c);
        let (state, time, write) = match (section, args.len()) {
            (Section::Field, 3) | (Section::Output, 3) => (Some(0), 1, Some(2)),
            (Section::Field, 5) => (Some(0), 2, Some(3)),
            (Section::Output, 5) => (Some(0), 2, Some(4)),
            (Section::Init, 2) => (None, 0, Some(1)),
            (Section::Init, 4) => (None, 1, Some(3)),
            (Section::Lag, 1) => (None, 0, None),
            (Section::Lag, 3) => (None, 1, None),
            _ => return Err(Error::new_spanned(c, "unsupported closure arguments")),
        };
        let mut names = BTreeMap::new();
        for p in input.params.iter().chain(input.covariates) {
            let k = p.to_string();
            if k == "time" || args.contains(&k) {
                return Err(Error::new_spanned(
                    p,
                    "ambiguous parameter or covariate binding",
                ));
            }
            names.insert(k.clone(), k);
        }
        if !args[time].is_empty() {
            names.insert(args[time].clone(), "time".into());
        }
        Ok(Self {
            input,
            section,
            names,
            state: state.map(|i| args[i].clone()),
            write: write.map(|i| args[i].clone()),
        })
    }

    fn expr(&self, e: &Expr) -> Result<String> {
        let unsupported = || {
            Error::new_spanned(
                e,
                format!(
                    "ode_with_source! requires explicit f64 arithmetic. Check expression {}",
                    quote!(#e)
                ),
            )
        };
        if self.section == Section::Field {
            if let Some((kind, input)) = ode_rhs_input(e)? {
                let op = if kind == OdeRouteKind::Bolus {
                    "bolus"
                } else {
                    "infusion"
                };
                return Ok(format!("{op}({input})"));
            }
        }
        match e {
            Expr::Path(_) => name(e)
                .and_then(|k| self.names.get(&k).cloned())
                .ok_or_else(unsupported),
            Expr::Index(_) => {
                let k = slot(e, self.state.as_deref())?;
                if !self.input.states.iter().any(|s| s == k.as_str()) {
                    return Err(unsupported());
                }
                Ok(k)
            }
            Expr::Lit(x) => {
                let Lit::Float(f) = &x.lit else {
                    return Err(Error::new_spanned(
                        e,
                        format!("expected f64, got {}", quote!(#x)),
                    ));
                };
                let value = f.base10_parse::<f64>()?;
                if !matches!(f.suffix(), "" | "f64") || !value.is_finite() {
                    return Err(Error::new_spanned(
                        e,
                        format!(
                            "expected finite f64, got {} suffix {}",
                            quote!(#f),
                            f.suffix()
                        ),
                    ));
                }
                Ok(format!("{value:?}"))
            }
            Expr::Group(g) if self.input.paired => self.expr(&g.expr),
            Expr::Paren(p) => self.expr(&p.expr),
            Expr::Unary(u) if matches!(u.op, UnOp::Neg(_)) => {
                Ok(format!("(-{})", self.expr(&u.expr)?))
            }
            Expr::Binary(x) => {
                let op = match x.op {
                    BinOp::Add(_) => "+",
                    BinOp::Sub(_) => "-",
                    BinOp::Mul(_) => "*",
                    BinOp::Div(_) => "/",
                    _ => return Err(unsupported()),
                };
                Ok(format!(
                    "({} {op} {})",
                    self.expr(&x.left)?,
                    self.expr(&x.right)?
                ))
            }
            Expr::MethodCall(m) if self.input.paired && m.turbofish.is_none() => {
                let op = m.method.to_string();
                let a = self.expr(&m.receiver)?;
                match (op.as_str(), m.args.len()) {
                    ("exp" | "ln" | "sin" | "cos" | "sqrt", 0) => Ok(format!("{op}({a})")),
                    ("powf" | "min" | "max", 1) => {
                        let b = self.expr(&m.args[0])?;
                        let method = if op == "powf" { "pow" } else { &op };
                        Ok(format!("{method}({a}, {b})"))
                    }
                    ("powi", 1) => {
                        let Expr::Lit(x) = &m.args[0] else {
                            return Err(unsupported());
                        };
                        let Lit::Int(n) = &x.lit else {
                            return Err(unsupported());
                        };
                        let k = n.base10_parse::<u8>()?;
                        if !(1..=16).contains(&k) {
                            return Err(unsupported());
                        }
                        Ok(format!("pow({a}, {k})"))
                    }
                    _ => Err(unsupported()),
                }
            }
            _ => Err(unsupported()),
        }
    }
}

pub(crate) fn lag_invocation(body: &Expr) -> Result<&syn::Macro> {
    let mac = match body {
        Expr::Macro(m) => &m.mac,
        Expr::Block(b) if b.label.is_none() => match b.block.stmts.as_slice() {
            [Stmt::Expr(Expr::Macro(m), None)] => &m.mac,
            [Stmt::Macro(m)] if m.semi_token.is_none() => &m.mac,
            _ => {
                return Err(Error::new_spanned(
                    body,
                    "expected a single lag! expression",
                ))
            }
        },
        _ => return Err(Error::new_spanned(body, "expected a lag! expression")),
    };
    if !mac.path.is_ident("lag") {
        return Err(Error::new_spanned(body, "expected lag!"));
    }
    Ok(mac)
}

struct Declaration<'a> {
    name: &'a syn::LitStr,
    params: &'a [syn::Ident],
    states: &'a [syn::Ident],
    outputs: &'a [SymbolicIndex],
    covariates: &'a [syn::Ident],
    routes: &'a [OdeRouteDecl],
    lag: Option<&'a ExprClosure>,
    init: Option<&'a ExprClosure>,
    diffeq: Option<&'a ExprClosure>,
    out: &'a ExprClosure,
    structure: Option<&'a syn::Ident>,
    paired: bool,
}

fn lower(input: &OdeInput) -> Result<String> {
    ode_declaration(input, true)
}

fn ode_declaration(input: &OdeInput, paired: bool) -> Result<String> {
    lower_model(&Declaration {
        name: &input.name,
        params: &input.params,
        states: &input.states,
        outputs: &input.outputs,
        covariates: &input.covariates,
        routes: &input.routes,
        lag: input.lag.as_ref(),
        init: input.init.as_ref(),
        diffeq: Some(&input.diffeq),
        out: &input.out,
        structure: None,
        paired,
    })
}

// Ordinary macros retain the unmodified native closure. Never assume that
// a user-defined macro, helper, type-dependent method or invisible group
// has the same semantics as its spelling in a generated model.
pub(crate) fn ordinary_ode(input: &OdeInput) -> Option<String> {
    if input.lag.is_some() {
        return None;
    }
    // A native bolus is a difference of two flows. In a combined
    // expression that subtraction may lose the entire dose.
    let Expr::Block(b) = input.diffeq.body.as_ref() else {
        return None;
    };
    let direct = b.block.stmts.iter().filter(|s| matches!(s,
        Stmt::Expr(Expr::Assign(x), _) if matches!(ode_rhs_input(&x.right), Ok(Some((OdeRouteKind::Bolus, _))))
    )).count();
    if direct
        != input
            .routes
            .iter()
            .filter(|r| r.kind == OdeRouteKind::Bolus)
            .count()
    {
        return None;
    }
    ode_declaration(input, false).ok()
}

pub(crate) fn ordinary_analytical(input: &AnalyticalInput) -> Option<String> {
    // All built-in kernels have one central rate channel.
    let central = usize::from(input.structure.to_string().ends_with("_with_absorption"));
    let mut infusions = input
        .routes
        .iter()
        .filter(|r| r.kind == OdeRouteKind::Infusion);
    if !input.derived.is_empty()
        || input.derive.is_some()
        || input.lag.is_some()
        || input.fa.is_some()
        || input.routes.is_empty()
        || infusions
            .next()
            .is_some_and(|r| input.states.get(central) != Some(&r.destination))
        || infusions.next().is_some()
    {
        return None;
    }
    lower_model(&Declaration {
        name: &input.name,
        params: &input.params,
        states: &input.states,
        outputs: &input.outputs,
        covariates: &input.covariates,
        routes: &input.routes,
        lag: None,
        init: input.init.as_ref(),
        diffeq: None,
        out: &input.out,
        structure: Some(&input.structure),
        paired: false,
    })
    .ok()
}

fn lower_model(input: &Declaration<'_>) -> Result<String> {
    let model = input.name.value();
    let fail = |msg: &str| Error::new_spanned(&input.name, msg);
    if !model.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        || !model.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(fail(
            "paired models require a simple name consisting of letters, digits and underscores",
        ));
    }
    let params: Vec<_> = input.params.iter().map(ToString::to_string).collect();
    let cov: Vec<_> = input.covariates.iter().map(ToString::to_string).collect();
    let states: Vec<_> = input.states.iter().map(ToString::to_string).collect();
    let outputs: Vec<_> = input.outputs.iter().map(SymbolicIndex::name).collect();
    let mut reserved = BTreeSet::<String>::new();
    let kind = if input.structure.is_some() {
        "analytical"
    } else {
        "ode"
    };
    let mut lines = vec![format!("name = {model}"), format!("kind = {kind}")];
    for (field, items) in [
        ("params", &params),
        ("covariates", &cov),
        ("states", &states),
        ("outputs", &outputs),
    ] {
        if !items.is_empty() {
            lines.push(format!("{field} = {}", items.join(", ")));
        }
        reserved.extend(items.iter().cloned());
    }
    if let Some(structure) = input.structure {
        for route in input.routes {
            let op = if route.kind == OdeRouteKind::Bolus {
                "bolus"
            } else {
                "infusion"
            };
            lines.push(format!("{op}({}) -> {}", route.input, route.destination));
        }
        lines.push(format!("structure = {structure}"));
    }
    reserved.extend(input.routes.iter().map(|r| r.input.name()));
    if reserved.iter().any(|k| {
        k.starts_with("pairedvar")
            || k.starts_with("__pharmsol")
            || k.starts_with("r#")
            || k == "time"
    }) {
        return Err(fail("paired models reserve time and the pairedvar and __pharmsol prefixes and require ordinary identifiers"));
    }
    reserved.extend(["bolus", "infusion"].map(|s| s.to_owned()));
    let mut count = 0usize;
    for (section, closure) in [
        (Section::Lag, input.lag),
        (Section::Init, input.init),
        (Section::Field, input.diffeq),
        (Section::Output, Some(input.out)),
    ] {
        let Some(c) = closure else { continue };
        let mut scope = Scope::new(input, c, section)?;
        let args = closure_param_names(c);
        let mut aliases = BTreeSet::new();
        if args.iter().any(|k| {
            !k.is_empty()
                && (reserved.contains(k)
                    || k.starts_with("__pharmsol")
                    || k.starts_with("r#")
                    || !aliases.insert(k))
        }) {
            return Err(Error::new_spanned(
                c,
                "a closure argument would shadow a declared symbol",
            ));
        }
        let mut done = BTreeSet::new();
        if section == Section::Lag {
            let call = lag_invocation(&c.body)?;
            let entries = Punctuated::<RoutePropertyEntry, Token![,]>::parse_terminated
                .parse2(call.tokens.clone())?;
            for entry in entries {
                let mut attrs = Attributes::default();
                attrs.visit_expr(&entry.value);
                if let Some(e) = attrs.0 {
                    return Err(e);
                }
                let route = entry.route.name();
                if !done.insert(route.clone()) {
                    return Err(Error::new_spanned(
                        &entry.value,
                        "duplicate delay assignment",
                    ));
                }
                lines.push(format!("lag({route}) = {}", scope.expr(&entry.value)?));
            }
            continue;
        }
        let (op, slots) = match section {
            Section::Field => ("dx", &states),
            Section::Output => ("out", &outputs),
            Section::Init => ("init", &states),
            Section::Lag => unreachable!(),
        };
        let Expr::Block(b) = c.body.as_ref() else {
            return Err(Error::new_spanned(c, "expected an equation block"));
        };
        if b.label.is_some() {
            return Err(Error::new_spanned(b, "unexpected labeled block"));
        }
        for stmt in &b.block.stmts {
            match stmt {
                Stmt::Local(local) if input.paired => {
                    let bad = || {
                        Error::new_spanned(
                            local,
                            "expected an immutable, unambiguous scalar binding",
                        )
                    };
                    let Pat::Ident(p) = &local.pat else {
                        return Err(bad());
                    };
                    let key = p.ident.to_string();
                    let init = local.init.as_ref().ok_or_else(bad)?;
                    if p.by_ref.is_some()
                        || p.mutability.is_some()
                        || p.subpat.is_some()
                        || init.diverge.is_some()
                        || args.contains(&key)
                        || reserved.contains(&key)
                        || scope.names.contains_key(&key)
                        || key.starts_with("pairedvar")
                        || key.starts_with("__pharmsol")
                        || key.starts_with("r#")
                        || key == "time"
                    {
                        return Err(bad());
                    }
                    let var = format!("pairedvar{count}");
                    count += 1;
                    lines.push(format!("{var} = {}", scope.expr(&init.expr)?));
                    scope.names.insert(key, var);
                }
                Stmt::Expr(Expr::Assign(x), _) => {
                    let k = slot(&x.left, scope.write.as_deref())?;
                    if !slots.contains(&k) || !done.insert(k.clone()) {
                        return Err(Error::new_spanned(
                            &x.left,
                            "unknown or multiply assigned target",
                        ));
                    }
                    lines.push(format!("{op}({k}) = {}", scope.expr(&x.right)?));
                }
                _ => {
                    return Err(Error::new_spanned(
                        stmt,
                        "expected an equation or immutable scalar binding",
                    ))
                }
            }
        }
        if section != Section::Init && done.len() != slots.len() {
            return Err(Error::new_spanned(c, "missing equation"));
        }
    }
    let src = lines.join("\n") + "\n";
    let compiled = pharmsol_dsl::compile_model(&src)
        .map_err(|e| fail(&format!("cannot compile the paired model: {e}")))?;
    let m = &compiled.metadata;
    if m.parameters.iter().map(|s| &s.name).ne(&params)
        || m.covariates.iter().map(|s| &s.name).ne(&cov)
        || m.states.iter().map(|s| &s.name).ne(&states)
        || m.outputs.iter().map(|s| &s.name).ne(&outputs)
        || m.routes.len() != input.routes.len()
        || m.routes.iter().zip(input.routes).any(|(slot, route)| {
            let kind = match route.kind {
                OdeRouteKind::Bolus => pharmsol_dsl::RouteKind::Bolus,
                OdeRouteKind::Infusion => pharmsol_dsl::RouteKind::Infusion,
            };
            slot.name != route.input.name()
                || slot.kind != Some(kind)
                || route.destination != slot.destination.state_name.as_str()
        })
    {
        return Err(fail("the compiled model changes argument or route order"));
    }
    Ok(src)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source(eq: &str) -> Result<String> {
        let input=syn::parse_str::<OdeInput>(&format!("name: \"demo\", params: [ke], states: [central], outputs: [cp], diffeq: |x, time, dx| {{ {eq} }}, out: |x, t, y| {{ y[cp] = x[central]; }}"))?;
        lower(&input)
    }
    #[test]
    fn straight_line_without_derivatives() {
        let src = source("let k = ke.exp() * (time + 0.25); dx[central]=infusion[1]-k*x[central];")
            .unwrap();
        assert!(src.contains("pairedvar0 = (exp(ke) * (time + 0.25))"));
        assert!(src.contains("dx(central) = (infusion(1) - (pairedvar0 * central))"));
    }
    #[test]
    fn refuse_sources_outside_the_shared_language() {
        for code in [
            "dx[central]=k_external(ke);",
            "dx[central]=x[some_state];",
            "dx[central]=if ke > 0.0 {0.0} else {1.0};",
            "dx[central]=1.0;dx[central]=0.0;",
            "let k=ke; let k=k+1.0; dx[central]=k;",
            "let mut k=ke; k+=1.0; dx[central]=k;",
            "let __pharmsol_bolus=ke; dx[central]=bolus[iv];",
            "let b=0.1_f32;dx[central]=b as f64;",
            "dx[central]=x[central].powi(-1);",
            "dx[central]=42;",
            "#[cfg(unix)] dx[central]=ke;",
            "return; dx[central]=ke;",
            "let k=ke;",
        ] {
            assert!(source(code).is_err(), "unexpectedly accepted {code}");
        }
    }

    #[test]
    fn refuse_injection_and_untracked_lag_code() {
        for code in [
            r#"name: "demo\nstates=other","#,
            r#"name: "demo", lag: |_t| {let k=ke; lag!{drug=>k}},"#,
            r#"name: "demo", lag: |_t| {lag!{drug=>external(ke)}},"#,
            r#"name: "demo", lag: |_t| {lag!{drug=>#[cfg(unix)] ke}},"#,
        ] {
            let s=format!("{code} params:[ke],states:[central],outputs:[cp],diffeq:|x,t,dx|{{dx[central]=bolus[drug]-ke*x[central];}},out:|x,t,y|{{y[cp]=x[central];}}");
            assert!(
                syn::parse_str::<OdeInput>(&s)
                    .and_then(|input| lower(&input))
                    .is_err(),
                "{s}"
            );
        }
    }
}
