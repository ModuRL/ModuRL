use serde_json::{Value, json};

use crate::cli::Target;

pub(crate) fn cuda_matmul_tf32() -> bool {
    #[cfg(feature = "cuda")]
    return cubek_std::config::MatmulConfig::get().allow_tf32;
    #[cfg(not(feature = "cuda"))]
    true
}

fn settings(target: Target) -> Value {
    if target == Target::Cpu {
        return json!({
            "fusion": "unavailable: CPU Flex",
            "autotuning": "not applicable",
            "tf32": null,
        });
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let level = {
        use burn_cubecl::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
        format!("{:?}", CubeClRuntimeConfig::get().autotune.level).to_lowercase()
    };
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let level = "unavailable";
    json!({
        "fusion": "enabled",
        "autotuning": "enabled",
        "autotune_level": level,
        "tf32": (target == Target::Cuda).then(|| json!({
            "matmul": cuda_matmul_tf32(),
            "convolution": true,
        })),
    })
}

pub(crate) fn add_settings(output: &mut Value, target: Target) {
    let Value::Object(settings) = settings(target) else {
        unreachable!();
    };
    output.as_object_mut().unwrap().extend(settings);
}

#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
#[test]
fn accelerator_features_enable_fusion_and_autotuning() {
    assert!(std::any::type_name::<burn_cubecl::Cube>().contains("Fusion<"));
    assert!(matches!(
        burn_cubecl::kernel::conv::ConvStrategy::default(),
        burn_cubecl::kernel::conv::ConvStrategy::Autotune
    ));
}
