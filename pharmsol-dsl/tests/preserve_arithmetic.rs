use pharmsol_dsl::{
    compile_model, compile_model_preserving_arithmetic,
    execution::{
        ExecutionAssignStmt, ExecutionExprKind as E, ExecutionModel, ExecutionStmtKind,
        ExecutionTargetKind, FunctionBody, ModelFunctionKind as F,
    },
    AnalyzedBinaryOp, ConstValue,
};

fn last_assignment(model: &ExecutionModel, kind: F) -> &ExecutionAssignStmt {
    let FunctionBody::Statements(program) = &model.function(kind).unwrap().body else {
        panic!("no statements for {kind:?}");
    };
    let ExecutionStmtKind::Assign(assign) = &program.body.statements.last().unwrap().kind else {
        panic!("no assignment for {kind:?}");
    };
    assign
}

#[test]
fn arithmetic_is_preserved_only_when_requested() {
    let src = r#"
name = precision
kind = ode
params = k
states = central
outputs = cp
lag(iv) = 0.1 + 0.2
init(central) = exp(0.125)
dx(central) = bolus(iv) * sqrt(0.5) + 1.0 / 3.0
out(cp) = -(0.1 + 0.2)
"#;
    let ordinary = compile_model(src).unwrap();
    let preserved = compile_model_preserving_arithmetic(src).unwrap();
    assert_eq!(ordinary.metadata, preserved.metadata);
    assert_eq!(ordinary.layout, preserved.layout);
    for kind in [
        F::Init,
        F::Dynamics,
        F::Outputs,
        F::RouteLag,
        F::RouteBioavailability,
    ] {
        let folded = &last_assignment(&ordinary, kind).value;
        let retained = &last_assignment(&preserved, kind).value;
        assert!(matches!(folded.kind, E::Literal(_)), "{kind:?}: {folded:?}");
        assert!(
            !matches!(retained.kind, E::Literal(_)),
            "{kind:?}: {retained:?}"
        );
        assert_eq!(retained.constant, None);
    }
    assert!(matches!(
        last_assignment(&preserved, F::RouteLag).value.kind,
        E::Binary {
            op: AnalyzedBinaryOp::Add,
            ..
        }
    ));
    let E::Unary { expr, .. } = &last_assignment(&preserved, F::Outputs).value.kind else {
        panic!("expected unary minus");
    };
    assert!(matches!(expr.kind, E::Binary { .. }));
}

#[test]
fn signed_literals_declared_constants_and_layout_indices_remain_fixed() {
    let src = r#"
model declared {
  kind ode
  constants { n = 1 + 1, fixed = 0.1 + 0.2 }
  states { a[n] }
  dynamics {
    ddt(a[0]) = 0
    ddt(a[n - 1]) = fixed
  }
  outputs { cp = pow(a[n - 1], -2) }
}
"#;
    let ordinary = compile_model(src).unwrap();
    let preserved = compile_model_preserving_arithmetic(src).unwrap();
    assert_eq!(ordinary, preserved);
    let dynamics = last_assignment(&preserved, F::Dynamics);
    assert_eq!(dynamics.value.constant, Some(ConstValue::Real(0.1 + 0.2)));
    let ExecutionTargetKind::StateDerivative(target) = &dynamics.target.kind else {
        panic!("missing derivative");
    };
    assert_eq!(target.len, 2);
    assert_eq!(
        target.index.as_ref().unwrap().constant,
        Some(ConstValue::Int(1))
    );
    let E::Call { args, .. } = &last_assignment(&preserved, F::Outputs).value.kind else {
        panic!("missing power");
    };
    assert_eq!(args[1].constant, Some(ConstValue::Int(-2)));
}

#[test]
fn two_to_the_63_does_not_saturate_at_the_signed_integer_limit() {
    let src = r#"
name = limit
kind = ode
params = k
states = a
outputs = cp
dx(a) = 0
out(cp) = 9223372036854775808 - 9223372036854774784
"#;
    let model = compile_model_preserving_arithmetic(src).unwrap();
    let E::Binary { lhs, rhs, .. } = &last_assignment(&model, F::Outputs).value.kind else {
        panic!("missing difference");
    };
    assert_eq!(lhs.constant, Some(ConstValue::Real(2f64.powi(63))));
    assert_eq!(rhs.constant, Some(ConstValue::Int(i64::MAX - 1023)));
}
