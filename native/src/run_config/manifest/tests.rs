use super::validation::validate_sha256;
use super::TrainingSpec;
use super::*;
use crate::features::{FeaturePolicy, FeatureRegistry};
use serde_json::{json, Value};

#[test]
fn target_attempts_are_absolute_and_clamped_to_each_invocation() {
    let training = TrainingSpec {
        seed: 42,
        cuda_device: 0,
        cuda_devices: vec![0, 1],
        attempts: 10_000,
        target_attempts: Some(250_000),
        batch_size: 4,
        checkpoint_every_attempts: 2_500,
        require_all_updates: false,
    };
    assert_eq!(training.attempts_for_progress(0).unwrap(), 10_000);
    assert_eq!(training.attempts_for_progress(249_995).unwrap(), 5);
    assert_eq!(training.attempts_for_progress(250_000).unwrap(), 0);
    assert!(training.attempts_for_progress(250_001).is_err());

    let legacy = TrainingSpec { target_attempts: None, attempts: 17, ..training };
    assert_eq!(legacy.attempts_for_progress(900).unwrap(), 17);
}

#[test]
fn rejects_wrong_schema_before_artifact_io() {
    let error = parse_run_manifest(br#"{"schema":"wrong"}"#).unwrap_err();
    assert!(error.contains("schema"));
}
#[test]
fn rejects_unknown_top_level_fields() {
    let error =
        parse_run_manifest(br#"{"schema":"cnot103_training_run_v1","invented_default":true}"#)
            .unwrap_err();
    assert!(error.contains("unknown field"));
}
fn explicit_test_contexts_json() -> Value {
    json!({
        "max_n": 3,
        "labeled_cuts": [{"n": 3, "a": [0]}],
        "restricted_intersections": [{"n": 3, "left": [0], "right": [1], "coordinates": [0]}],
        "rank_increment_probes": [{"n": 3, "span_rows": [0], "coordinates": [0], "candidate_support": []}],
        "alphabet": {
            "dimension": 3,
            "id": "all_to_all_unit_cnot:3",
            "gates": [
                {"control":0,"target":1},{"control":0,"target":2},
                {"control":1,"target":0},{"control":1,"target":2},
                {"control":2,"target":0},{"control":2,"target":1}
            ],
            "costs": [1,1,1,1,1,1]
        },
        "selected_residual_gates": [{"control":0,"target":1}],
        "block_parity_contexts": [{"n":3,"sources":[0],"targets":[1]}],
        "max_parity_patterns": 1024,
        "max_parity_pairs": 4096,
        "matrix_boundaries": [{
            "n":3,"inputs":[0],"outputs":[2],"protected_inputs":[],
            "zero_outputs":[],"weights":[]
        }],
        "max_boundary_ports": 8,
        "max_boundary_equations": 1024,
        "paid_basis_contexts": [{"dimension":3,"source_wires":[0],"target_wires":[1]}],
        "paid_shear_config": {"local_width":2,"sweeps":1},
        "template_response": {
            "choices":[
                {"kind":"add","control":0,"target":1},
                {"kind":"swap","control":1,"target":2}
            ],
            "points":[[
                {"numerator":1,"denominator":2},
                {"numerator":1,"denominator":2}
            ]],
            "budgets":{
                "max_width":3,"max_assignments":16,
                "max_evaluations":128,"max_bytes":65536
            }
        },
        "bilinear_contexts":[{
            "n":3,"rows":[0],"columns":[1],"hidden_width":1,
            "u_rows":[[1]],"v_rows":[[1]],"q":1,
            "a0_rows":[[0]],"d0_rows":[[0]]
        }],
        "shared_relation_contexts":[{
            "n":3,"rows":[0],"coordinates":[1],"covectors":[[1]]
        }],
        "frequency_contexts":[{
            "n":3,"sources":[0],"internal":[1],"targets":[2],
            "central_rows":[[1]]
        }],
        "positive_packet_contexts":[{
            "n":3,"gates":[[0,1]],
            "factors":[{"scope":[0],"allowed":["0","1"]}]
        }],
        "i09_contexts":[{
            "n":3,"horizon":1,"cut":0,"prefix_bits":[],
            "allowed_gates":[[0,1],[0,2],[1,0],[1,2],[2,0],[2,1]]
        }],
        "i09_limits":{"max_variables":1024,"max_equations":4096,"max_bytes":1048576},
        "i10_config":{"max_n":3,"max_degree":1,"max_layer_states":4096,"max_transitions":65536}
    })
}

#[test]
fn explicit_context_bundle_registers_all_model_input_ids() {
    let contexts: FeatureContextsSpec = serde_json::from_value(explicit_test_contexts_json())
        .expect("complete explicit test profile must parse");
    let registry = FeatureRegistry::with_all_model_input_providers(
        contexts
            .build()
            .expect("context constructors must validate"),
    )
    .expect("complete profile providers must register");
    let mut policy = FeaturePolicy::all_model_inputs_augmentation_only("test-profile");
    policy.solver_assisted = true;
    assert_eq!(
        registry
            .selected_specs(&policy)
            .expect("all inputs selected")
            .len(),
        crate::schema::MODEL_INPUT_COUNT
    );
}

#[test]
fn explicit_context_bundle_parses_and_binds_multi_width_c10() {
    let mut value = explicit_test_contexts_json();
    value["selected_residual_additional_contexts"] = json!([{
        "alphabet": {
            "dimension":2, "id":"all_to_all_unit_cnot:2",
            "gates":[{"control":0,"target":1},{"control":1,"target":0}],
            "costs":[1,1]
        },
        "gates":[{"control":1,"target":0}]
    }]);
    let contexts: FeatureContextsSpec = serde_json::from_value(value.clone()).unwrap();
    let contexts = contexts.build().unwrap();
    assert_eq!(contexts.selected_residual_additional_contexts.len(), 1);
    let registry = FeatureRegistry::with_all_model_input_providers(contexts).unwrap();
    let c10 = crate::FeatureId::new(b'C', 10).unwrap();
    assert!(registry.specs()[c10.index()].producer_version.starts_with("selected_residual_rank_multi_v1:"));
    value["selected_residual_additional_contexts"][0]["alphabet"] = value["alphabet"].clone();
    let duplicate: FeatureContextsSpec = serde_json::from_value(value).unwrap();
    assert!(FeatureRegistry::with_all_model_input_providers(duplicate.build().unwrap()).is_err());
}

fn complete_manifest_value() -> Value {
    let contexts = explicit_test_contexts_json();
    let alphabet = contexts["alphabet"].clone();
    let value = json!({
        "schema": RUN_SCHEMA,
        "dataset": {"path":"frozen.json","sha256":"a".repeat(64)},
        "exact_catalogs": {"path":"catalogs.json","sha256":"b".repeat(64)},
        "checkpoint_dir":"runs/test",
        "resume":false,
        "training":{
            "seed":42,"cuda_device":0,"attempts":1,
            "batch_size":1,"checkpoint_every_attempts":1
        },
        "feature_policy":{
            "schema_id":"runtime_packet_layout_v24",
            "solver_assisted":true,"evaluations":null,"max_bytes":null
        },
        "model":{
            "wire_dim":8,"pair_dim":4,"structural_blocks":2,
            "attention_heads":2,"feedforward_dim":16,
            "fusion_blocks":1,"basis_proposal_hidden_dim":8
        },
        "optimizer":{
            "learning_rate":0.0001,"beta1":0.9,"beta2":0.999,
            "epsilon":0.00000001,"weight_decay":0.01
        },
        "objective":{
            "bellman_weight":1.0,"supervision_weight":1.0,
            "qhat_weight":0.1,"teacher_weight":0.0,
            "neighbor_chunk_size":8,"teacher_temperature":4.0
        },
        "alphabets":[alphabet],
        "feature_contexts":contexts
    });
    value
}

#[test]
fn complete_manifest_parses_with_explicit_null_limits() {
    let value = complete_manifest_value();
    let parsed = parse_run_manifest(&serde_json::to_vec(&value).unwrap())
        .expect("complete manifest must parse without opening its artifacts");
    assert_eq!(
        parsed.validate_feature_profile().unwrap(),
        crate::schema::MODEL_INPUT_COUNT
    );
    assert_eq!(parsed.training.attempts, 1);
    let mut zero_target = value.clone();
    zero_target["training"]["target_attempts"] = json!(0);
    assert!(parse_run_manifest(&serde_json::to_vec(&zero_target).unwrap()).is_err());
    assert!(!parsed.objective.adaptive_neighbor_chunk);
    assert!(parsed.feature_policy.evaluations.0.is_none());
    assert!(parsed.feature_policy.max_bytes.0.is_none());
    let mut sequential = value.clone();
    sequential["objective"]["sequential_batch_gradients"] = json!(true);
    let parsed = parse_run_manifest(&serde_json::to_vec(&sequential).unwrap()).unwrap();
    assert!(parsed.objective.sequential_batch_gradients);
    let mut limited = value.clone();
    limited["feature_policy"]["schema_id"] = json!(crate::schema::MISSING_TOKEN_LAYOUT_ID);
    limited["feature_contexts"]["f08_max_n"] = json!(2);
    parse_run_manifest(&serde_json::to_vec(&limited).unwrap())
        .expect("v25 must accept a separate F08 width limit");
    limited["feature_contexts"]["f08_max_changed_rows"] = json!(1);
    parse_run_manifest(&serde_json::to_vec(&limited).unwrap())
        .expect("v25 must accept a per-state F08 guard");
    for invalid in [0, 4] {
        limited["feature_contexts"]["f08_max_changed_rows"] = json!(invalid);
        assert!(parse_run_manifest(&serde_json::to_vec(&limited).unwrap()).is_err());
    }
    limited["feature_contexts"].as_object_mut().unwrap().remove("f08_max_changed_rows");
    limited["feature_contexts"]["f08_max_component_events"] = json!(3);
    parse_run_manifest(&serde_json::to_vec(&limited).unwrap())
        .expect("v25 must accept a per-component F08 guard");
    for invalid in [0, 4] {
        limited["feature_contexts"]["f08_max_component_events"] = json!(invalid);
        assert!(parse_run_manifest(&serde_json::to_vec(&limited).unwrap()).is_err());
    }
    limited["feature_contexts"].as_object_mut().unwrap().remove("f08_max_component_events");
    limited["feature_contexts"]["f08_max_history_counts"] = json!(16);
    parse_run_manifest(&serde_json::to_vec(&limited).unwrap())
        .expect("v25 must accept a total F08 history-call guard");
    limited["feature_contexts"]["f08_max_history_counts"] = json!(0);
    assert!(parse_run_manifest(&serde_json::to_vec(&limited).unwrap()).is_err());
    limited["feature_contexts"].as_object_mut().unwrap().remove("f08_max_history_counts");
    let mut cached = limited.clone();
    cached["objective"]["cache_root_f08"] = json!(true);
    let parsed = parse_run_manifest(&serde_json::to_vec(&cached).unwrap()).unwrap();
    assert!(parsed.objective.cache_root_f08);
    cached["feature_policy"]["evaluations"] = json!(100);
    assert!(parse_run_manifest(&serde_json::to_vec(&cached).unwrap()).is_err());
    cached["feature_policy"]["evaluations"] = Value::Null;
    cached["feature_contexts"].as_object_mut().unwrap().remove("f08_max_n");
    cached["feature_policy"]["schema_id"] = json!("runtime_packet_layout_v24");
    assert!(parse_run_manifest(&serde_json::to_vec(&cached).unwrap()).is_err());
    let mut adaptive = limited.clone();
    adaptive["objective"]["adaptive_neighbor_chunk"] = json!(true);
    let parsed = parse_run_manifest(&serde_json::to_vec(&adaptive).unwrap()).unwrap();
    assert!(parsed.objective.adaptive_neighbor_chunk);
    adaptive["feature_policy"]["evaluations"] = json!(100);
    assert!(parse_run_manifest(&serde_json::to_vec(&adaptive).unwrap()).is_err());
    adaptive["feature_policy"]["evaluations"] = Value::Null;
    adaptive["feature_contexts"]
        .as_object_mut()
        .unwrap()
        .remove("f08_max_n");
    adaptive["feature_policy"]["schema_id"] = json!("runtime_packet_layout_v24");
    assert!(parse_run_manifest(&serde_json::to_vec(&adaptive).unwrap()).is_err());
    for invalid in [1, 4] {
        limited["feature_contexts"]["f08_max_n"] = json!(invalid);
        assert!(parse_run_manifest(&serde_json::to_vec(&limited).unwrap()).is_err());
    }
    limited["feature_contexts"]["f08_max_n"] = json!(2);
    limited["feature_policy"]["schema_id"] = json!("runtime_packet_layout_v24");
    assert!(parse_run_manifest(&serde_json::to_vec(&limited).unwrap()).is_err());
    let mut intervals = value;
    intervals.as_object_mut().unwrap().remove("exact_catalogs");
    intervals["feature_policy"]
        .as_object_mut()
        .unwrap()
        .remove("schema_id");
    let parsed = parse_run_manifest(&serde_json::to_vec(&intervals).unwrap()).unwrap();
    assert!(parsed.exact_catalogs.is_none());
    assert_eq!(
        parsed.feature_policy.schema_id,
        crate::schema::MISSING_TOKEN_LAYOUT_ID
    );
}

#[test]
fn feature_profile_rejects_context_alphabet_absent_from_objectives() {
    let mut incompatible = complete_manifest_value();
    let objective_gates: Vec<_> = (0..4)
        .flat_map(|control| {
            (0..4).filter_map(move |target| {
                (control != target).then(|| json!({"control":control,"target":target}))
            })
        })
        .collect();
    incompatible["alphabets"] = json!([{
        "dimension":4,
        "id":"all_to_all_unit_cnot:4",
        "gates":objective_gates,
        "costs":vec![1; 12]
    }]);
    let parsed = parse_run_manifest(&serde_json::to_vec(&incompatible).unwrap()).unwrap();
    let error = parsed
        .validate_feature_profile()
        .expect_err("feature contexts must use an objective alphabet");
    assert!(error.contains("feature-context alphabet must exactly match an objective alphabet"));
    let mut incompatible_additional = complete_manifest_value();
    incompatible_additional["feature_contexts"]["selected_residual_additional_contexts"] = json!([{
        "alphabet": {
            "dimension":2,
            "id":"all_to_all_unit_cnot:2",
            "gates":[{"control":0,"target":1},{"control":1,"target":0}],
            "costs":[1,1]
        },
        "gates":[{"control":1,"target":0}]
    }]);
    let parsed = parse_run_manifest(&serde_json::to_vec(&incompatible_additional).unwrap()).unwrap();
    let error = parsed
        .validate_feature_profile()
        .expect_err("additional feature contexts must use an objective alphabet");
    assert!(error.contains("feature-context alphabet must exactly match an objective alphabet"));
}

#[test]
fn sha_pins_are_lowercase_and_exactly_256_bits() {
    assert!(validate_sha256(&"a".repeat(64), "test").is_ok());
    assert!(validate_sha256(&"A".repeat(64), "test").is_err());
    assert!(validate_sha256(&"a".repeat(63), "test").is_err());
}
