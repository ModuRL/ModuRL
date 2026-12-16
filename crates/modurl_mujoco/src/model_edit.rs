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
    if (candidate_opt.enableflags & ipc_bit) != 0 {
        if (candidate_opt.enableflags & (mjtEnableBit::mjENBL_FWDINV as i32)) != 0 {
            return Err(MujocoError::InvalidInput(
                "opt.enableflags cannot combine mjENBL_IPC with mjENBL_FWDINV".into(),
            ));
        }
        if (candidate_opt.enableflags & (mjtEnableBit::mjENBL_SLEEP as i32)) != 0 {
            return Err(MujocoError::InvalidInput(
                "opt.enableflags cannot combine mjENBL_IPC with mjENBL_SLEEP".into(),
            ));
        }
    }

    for (index, &simple) in original.body_simple().iter().enumerate() {
        if simple != 0 {
            let ipos_changed = original.body_ipos()[index]
                .iter()
                .zip(candidate.body_ipos()[index])
                .any(|(original, candidate)| original.to_bits() != candidate.to_bits());
            if ipos_changed {
                return Err(MujocoError::InvalidInput(format!(
                    "runtime edits to body_ipos for simple body {index} are not allowed"
                )));
            }
            let iquat_changed = original.body_iquat()[index]
                .iter()
                .zip(candidate.body_iquat()[index])
                .any(|(original, candidate)| original.to_bits() != candidate.to_bits());
            if iquat_changed {
                return Err(MujocoError::InvalidInput(format!(
                    "runtime edits to body_iquat for simple body {index} are not allowed"
                )));
            }
        }
    }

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
