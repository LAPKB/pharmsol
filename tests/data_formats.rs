use pharmsol::prelude::data::{read_monolix, read_nonmem, Data, Event};
use pharmsol::Censor;
use tempfile::NamedTempFile;

#[test]
fn equivalent_tables_produce_the_same_schedule() {
    let nonmem = NamedTempFile::new().unwrap();
    let monolix = NamedTempFile::new().unwrap();
    std::fs::write(
        nonmem.path(),
        "#ID  TIME EVID MDV AMT RATE CMT DVID DV ADDL II WT\n\
         01   0    1    1   100 50   2   .    0  1    8  70\n\
         01   3    0    0   0   0    3   1    12 0    0  .\n\
         01   12   0    0   0   0    3   1    8  0    0  .\n",
    )
    .unwrap();
    std::fs::write(
        monolix.path(),
        "id,time,amt,tinf,adm,ytype,y,addl,ii,wt\n\
         01,0,100,2,2.0,.,.,1,8,70\n\
         01,3,.,.,.,1,12,.,.,.\n\
         01,12,.,.,.,1,8,.,.,.\n",
    )
    .unwrap();
    let nm = read_nonmem(nonmem.path()).unwrap();
    let mlx = read_monolix(monolix.path()).unwrap();
    let expected = Data::from_pmetrics_csv_bytes(
        b"ID,TIME,EVID,DOSE,DUR,INPUT,OUT,OUTEQ,WT\n\
          01,0,1,100,2,2,.,.,70\n\
          01,3,0,.,.,.,12,1,.\n\
          01,8,1,100,2,2,.,.,.\n\
          01,12,0,.,.,.,8,1,.\n",
    )
    .unwrap();
    for data in [nm, mlx] {
        assert_eq!(
            data.to_pmetrics_csv_bytes().unwrap(),
            expected.to_pmetrics_csv_bytes().unwrap()
        );
    }
}

#[test]
fn nonmem_infers_doses_and_uses_cmt_without_dvid() {
    let data = Data::from_nonmem_csv_bytes(
        b"ID,TIME,AMT,CMT,DV,MDV,WT\n\
          A,0,50,2.00,0,1,60\n\
          A,1,0,.,999,1,61\n\
          A,2,0,3,-99,0,.\n\
          B,1,0,0,0,0,.\n",
    )
    .unwrap();
    let occ = &data.get_subject("A").unwrap().occasions()[0];
    assert!(
        matches!(occ.events(), [Event::Bolus(b), Event::Observation(o)]
        if b.input() == 2 && o.outeq() == 3 && o.value() == Some(-99.0))
    );
    assert_eq!(
        occ.covariates().get_covariate("wt").unwrap().observations(),
        [(0.0, 60.0), (1.0, 61.0)]
    );
    assert!(
        matches!(data.get_subject("B").unwrap().occasions()[0].events(),
        [Event::Observation(o)] if o.outeq() == 1 && o.value() == Some(0.0))
    );
}

#[test]
fn delimited_tables_preserve_quoted_ids_and_prediction_only_rows() {
    let text = "\u{feff}TiMe,ID,EVID,DV,DVID,WT!\r\n\
                0,\"a,b\",0,,01,70\r\n\
                1,\"a,b\",0,NA,01,\r\n\
                2,\"a,b\",0,0,01,71\r\n";
    for read in [Data::from_monolix_csv_bytes, Data::from_nonmem_csv_bytes] {
        let data = read(text.as_bytes()).unwrap();
        let occasion = &data.get_subject("a,b").unwrap().occasions()[0];
        assert!(matches!(occasion.events(),
            [Event::Observation(a), Event::Observation(b), Event::Observation(c)]
            if a.value().is_none() && b.value().is_none()
            && c.value() == Some(0.0) && c.outeq().as_str() == "01"));
        let wt = occasion.covariates().get_covariate("wt").unwrap();
        assert_eq!(wt.interpolate(1.0).unwrap(), 70.0);
    }
}

#[test]
fn monolix_handles_ignored_values_and_censoring() {
    let data = Data::from_monolix_csv_bytes(
        b"ID;TIME;AMT;RATE;DV;OBSID;MDV;CENS;LIMIT;WT\n\
          A;0;10;-1;0;cp;1;0;.;60\n\
          A;1;.;.;ignored;cp;2;.;.;61\n\
          A;2;.;.;0.5;cp;0;1;.;.\n\
          A;3;.;.;100;pd;0;-1;.;.\n",
    )
    .unwrap();
    let occ = &data.subjects()[0].occasions()[0];
    assert!(matches!(occ.events(),
        [Event::Bolus(b), Event::Observation(low), Event::Observation(high)]
        if b.input() == 1 && b.amount() == 10.0
        && low.outeq().as_str() == "cp" && low.censoring() == Censor::BLOQ
        && high.outeq().as_str() == "pd" && high.censoring() == Censor::ALOQ));
    assert_eq!(
        occ.covariates().get_covariate("wt").unwrap().observations(),
        [(0.0, 60.0), (1.0, 61.0)]
    );
}

#[test]
fn monolix_rejects_simultaneous_doses_and_observations_in_either_order() {
    for rows in ["A,2,100,10", "A,2,100,.\nA,2,.,10", "A,2,.,10\nA,2,100,."] {
        let input = format!("ID,TIME,AMT,Y\n{rows}");
        let err = Data::from_monolix_csv_bytes(input.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("subject `A`") && err.contains("time 2") && err.contains("post-dose"),
            "{err}"
        );
    }
}

#[test]
fn nonmem_preserves_pre_dose_samples_and_rejects_post_dose_samples_at_the_same_time() {
    let data =
        Data::from_nonmem_csv_bytes(b"ID,TIME,EVID,AMT,DV\nA,0,0,.,0\nA,-0,1,100,.\nA,1,0,.,9")
            .unwrap();
    assert!(matches!(data.subjects()[0].occasions()[0].events(),
        [Event::Observation(pre), Event::Bolus(_), Event::Observation(post)]
        if pre.value() == Some(0.0) && post.value() == Some(9.0)));

    let err =
        Data::from_nonmem_csv_bytes(b"ID,TIME,EVID,AMT,DV\nA,0,1,100,.\nA,0,2,.,.\nA,0,0,.,10")
            .unwrap_err()
            .to_string();
    assert!(
        err.contains("subject `A`") && err.contains("time 0") && err.contains("post-dose"),
        "{err}"
    );
}

#[test]
fn tied_events_are_checked_after_dose_expansion_within_each_occasion() {
    for read in [Data::from_monolix_csv_bytes, Data::from_nonmem_csv_bytes] {
        let err = read(b"ID,TIME,EVID,AMT,ADDL,II,DV\nA,0,1,100,2,8,.\nA,16,0,.,.,.,10")
            .unwrap_err()
            .to_string();
        assert!(err.contains("time 16"), "{err}");

        let data =
            read(b"ID,TIME,EVID,AMT,DV\nA,0,1,100,.\nA,0,3,.,.\nA,0,0,.,10\nB,0,1,20,.").unwrap();
        assert_eq!(data.get_subject("A").unwrap().occasions().len(), 2);
    }
}

#[test]
fn timing_checks_include_predictions_but_skip_ignored_measurements() {
    for read in [Data::from_monolix_csv_bytes, Data::from_nonmem_csv_bytes] {
        let input = "ID,TIME,EVID,AMT,RATE,MDV,DV\nA,0,4,50,10,1,.\nA,0,0,.,.,";
        let err = read(format!("{input}0,.").as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("post-dose"), "{err}");

        let data = read(format!("{input}1,10").as_bytes()).unwrap();
        assert!(matches!(
            data.subjects()[0].occasions()[0].events(),
            [Event::Infusion(_)]
        ));
    }
}

#[test]
fn only_nonmem_requires_contiguous_subject_blocks() {
    let input = b"ID,TIME,AMT,DV\n1,0,100,.\n2,0,50,.\n1,1,.,9";
    let err = Data::from_nonmem_csv_bytes(input).unwrap_err().to_string();
    assert!(err.contains("ID `1`") && err.contains("block"), "{err}");

    let data = Data::from_monolix_csv_bytes(input).unwrap();
    assert_eq!(data.subjects().len(), 2);
    assert_eq!(
        data.get_subject("1").unwrap().occasions()[0].events().len(),
        2
    );
}

#[test]
fn explicit_events_keep_resets_and_covariate_only_rows() {
    let data = Data::from_nonmem_csv_bytes(
        b"ID\tTIME\tEVID\tAMT\tDV\tWT\n\
          1\t0\t1\t10\t.\t.\n\
          1\t0\t3\t.\t.\t70\n\
          1\t1\t2\t.\t999\t71\n\
          1\t2\t0\t.\t5\t.\n\
          1\t0\t4\t20\t0\t.\n",
    )
    .unwrap();
    let occ = data.subjects()[0].occasions();
    assert_eq!(occ.len(), 3);
    assert!(matches!(occ[1].events(), [Event::Observation(o)] if o.value() == Some(5.0)));
    assert_eq!(
        occ[1]
            .covariates()
            .get_covariate("wt")
            .unwrap()
            .observations(),
        [(0.0, 70.0), (1.0, 71.0)]
    );
    assert!(matches!(occ[2].events(), [Event::Bolus(b)] if b.amount() == 20.0));
}

#[test]
fn monolix_explicit_events_override_implicit_dose_and_observation_rules() {
    let data = Data::from_monolix_csv_bytes(
        b"ID,TIME,EVID,MDV,AMT,ADM,RATE,CONC\n\
          1,0,1,0,20,iv,5,0\n\
          1,1,0,0,ignored,.,.,6\n\
          1,2,0,1,.,.,.,99\n\
          1,0,3,1,10,oral,.,.\n\
          1,0,4,0,0,.,.,.\n\
          1,1,0,0,.,.,.,3\n",
    )
    .unwrap();
    let occasions = data.subjects()[0].occasions();
    assert_eq!(occasions.len(), 3);
    assert!(
        matches!(occasions[0].events(), [Event::Infusion(d), Event::Observation(o)]
        if d.duration() == 4.0 && d.input().as_str() == "iv" && o.value() == Some(6.0))
    );
    assert!(matches!(occasions[1].events(), [Event::Bolus(d)] if d.input().as_str() == "oral"));
    assert!(matches!(occasions[2].events(), [Event::Observation(o)] if o.value() == Some(3.0)));
}

#[test]
fn monolix_resets_overlapping_periods_but_preserves_continuous_time() {
    let data = Data::from_monolix_csv_bytes(
        b"ID,TIME,OCC,AMT,Y\n\
          A,0,10,10,.\n\
          A,2,10,.,6\n\
          A,8,20,20,.\n\
          B,0,10,10,.\n\
          A,0,30,.,3\n",
    )
    .unwrap();
    let periods = data.get_subject("A").unwrap().occasions();
    assert_eq!(periods.len(), 2);
    assert_eq!(periods[0].events().len(), 3);
    let occ = periods[0].covariates().get_covariate("occ").unwrap();
    assert_eq!(occ.interpolate(7.0).unwrap(), 10.0);
    assert_eq!(occ.interpolate(8.0).unwrap(), 20.0);
    assert!(matches!(periods[1].events(), [Event::Observation(o)] if o.value() == Some(3.0)));
}

#[test]
fn rejects_control_files_and_ambiguous_mappings() {
    for (input, message) in [
        ("$INPUT ID TIME AMT DV\n$DATA data.csv", "Control"),
        ("<DATAFILE>\n[FILEINFO]\nfile = 'data.csv'", "project"),
        ("1,0,0,5\n", "ID"),
        ("ID,DV\n1,0\n", "TIME"),
        ("ID,TIME,DATE,DV\n", "TIME"),
        ("ID TIME DV\n1 0\n", "field count"),
        ("ID,TIME,AMT,MEASURE\n1,1,.,7\n", "DV"),
        ("ID,TIME,DV,dv\n", "duplicate"),
        ("ID,TIME,DV,WT,wt!\n", "duplicate"),
    ] {
        for read in [Data::from_monolix_csv_bytes, Data::from_nonmem_csv_bytes] {
            let err = read(input.as_bytes()).unwrap_err().to_string();
            assert!(err.contains(message), "{input} gave {err}");
        }
    }
    assert!(Data::from_monolix_csv_bytes(b"ID,TIME,Y,DV\n").is_err());
}

#[test]
fn rejects_unrepresentable_doses_and_invalid_values() {
    for (input, message) in [
        ("ID,TIME,AMT,RATE\n1,0,2,-2", "RATE"),
        ("ID,TIME,AMT,RATE\n1,0,1e-300,1e300", "RATE"),
        ("ID,TIME,AMT,CMT\n1,0,3,-2", "CMT"),
        ("ID,TIME,DV,EVID,CMT\n1,0,.,2,1", "CMT"),
        ("ID,TIME,AMT,SS,II\n1,0,3,1,12", "SS"),
        ("ID,TIME,AMT,ADDL\n1,0,3,1", "II"),
        ("ID,TIME,AMT,ADDL,II\n1,0,3,0.5,12", "ADDL"),
        ("ID,TIME,AMT,ADDL,II\n1,0,3,-1,12", "ADDL"),
        ("ID,TIME,AMT,EVID\n1,0,.,1", "AMT"),
        ("ID,TIME,DV,EVID\n1,0,1,9", "EVID"),
        ("ID,TIME,DV,MDV\n1,0,1,100", "MDV"),
        ("ID,TIME,DV\n1,0,NaN", "DV"),
        ("ID,TIME,DV,SEX\n1,0,5,F", "sex"),
    ] {
        let err = Data::from_nonmem_csv_bytes(input.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains(message), "{input} gave {err}");
    }
    for input in [
        "ID,TIME,Y,CENS,LIMIT\n1,1,2,1,0",
        "ID,TIME,Y,CENS\n1,1,.,-1",
        "ID,TIME,AMT,RATE,TINF\n1,0,10,2,3",
    ] {
        let err = Data::from_monolix_csv_bytes(input.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("row 2"), "{input} gave {err}");
    }
}
