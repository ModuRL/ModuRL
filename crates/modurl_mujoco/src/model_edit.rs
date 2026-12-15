use mujoco_rs::{mujoco_c::mjtEnableBit, prelude::MjModel};

use crate::MujocoError;

fn validate_unchanged<T: PartialEq + ?Sized>(
    field: &str,
    original: &T,
    candidate: &T,
) -> Result<(), MujocoError> {
    if original == candidate {
        Ok(())
    } else {
        Err(MujocoError::InvalidInput(format!(
            "runtime edits to {field} are not allowed"
        )))
    }
}

pub(crate) fn validate_runtime_edit(
    original: &MjModel,
    candidate: &MjModel,
) -> Result<(), MujocoError> {
    macro_rules! frozen {
        ($($field:ident),* $(,)?) => {
            $(validate_unchanged(
                stringify!($field),
                original.$field(),
                candidate.$field(),
            )?;)*
        };
    }

    // Frozen fields remain safe-mutable in mujoco-rs 7.2.0 but are compiler-derived or runtime-unsafe in MuJoCo 3.17.0.
    frozen! {
        body_sameframe, dof_simplenum, tree_sleep_policy, geom_sameframe, site_sameframe,
        flex_selfcollide, flex_activelayers, flex_passive, flex_edgeequality, flexedge_rigid,
        pair_signature, exclude_signature, sensor_datatype, sensor_needstage,
    }

    let original_opt = original.opt();
    let candidate_opt = candidate.opt();
    macro_rules! unchanged_options {
        ($($field:ident),* $(,)?) => {
            $(validate_unchanged(
                concat!("opt.", stringify!($field)),
                &original_opt.$field,
                &candidate_opt.$field,
            )?;)*
        };
    }
    unchanged_options! {
        integrator, cone, jacobian, solver, ccd_iterations, sdf_initpoints, sdf_iterations,
    }
    let ipc_bit = mjtEnableBit::mjENBL_IPC as i32;
    validate_unchanged(
        "opt.enableflags (mjENBL_IPC)",
        &(original_opt.enableflags & ipc_bit),
        &(candidate_opt.enableflags & ipc_bit),
    )?;

    for (field, value) in [
        ("opt.iterations", candidate_opt.iterations),
        ("opt.ls_iterations", candidate_opt.ls_iterations),
        ("opt.noslip_iterations", candidate_opt.noslip_iterations),
    ] {
        if value < 0 {
            return Err(MujocoError::InvalidInput(format!(
                "{field} must be non-negative"
            )));
        }
    }

    Ok(())
}
