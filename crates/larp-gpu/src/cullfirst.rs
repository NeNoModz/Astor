//! The title's culling on the card never runs without its pipelines
//! (`LARP_CULL_FIRST`, on; `=0` or `=off` disables it). Ported from DILIH's
//! `DILIH_CULL_FIRST` (`cullwatch`).
//!
//! Each frame the title builds a depth pyramid (`CS_InitDepthPyramid3x3`,
//! `CS_DepthPyramid2`/`4`, `PS_DownsampleMinDepth`), resets its counts
//! (`CS_InitBatchCullDispatchArgs`, `CS_BatchCullInitArgs`,
//! `CS_InitTotalCulledMeshlets`, `CS_ClearCulledMeshletOffsets`,
//! `CS_AllocBatchCSCullOutput`) and culls (`CS_BatchCullMeshlets` and its
//! forms, `CS_Prop_`/`Tree_`/`Grass_`/`Slod_`/`Simple_BatchCull`,
//! `CS_Visibility`, `CS_CullMaskPass`) into the counts its indirect mesh
//! dispatches read. One of them dropped leaves those draws with another
//! frame's counts: trees and objects flicker in and out. So a pipeline with
//! one of these programs is waited for however long it takes to make (as
//! every pipeline is where the title's watchdog is fed,
//! `crate::pipeline::make`), and `LARP_SKIP_PIPELINES` does not skip it.

use std::sync::OnceLock;

/// The program name a shader container carries (`group:Name_hash`, ending
/// in `_Wrapped` in the container), as DILIH reads it.
pub(crate) fn program_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    (at - start >= 4).then(|| std::str::from_utf8(&container[start..at]).ok()).flatten()
}

/// A program name without its group (`group:`) and its hash suffix (`_445ed429`).
fn bare(name: &str) -> &str {
    let name = name.rsplit(':').next().unwrap_or(name);
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => head,
        _ => name,
    }
}

/// Whether the program named `name` builds the depth pyramid, resets the
/// culling's counts or culls (DILIH's `Role::chain`).
pub(crate) fn in_chain(name: &str) -> bool {
    let n = bare(name);
    let has = |s: &str| n.contains(s);
    has("DepthPyramid")
        || has("DownsampleMinDepth")
        || has("HiZ")
        || has("Hiz")
        || has("BatchCull")
        || has("CullMeshlets")
        || has("CulledMeshlet")
        || has("BatchCSCull")
        || has("BatchNoCull")
        || has("CullMaskPass")
        || n == "CS_Visibility"
}

/// Classify once per unique container. Compute pipelines already have
/// lasting outputs. Ignore group names such as Shadow:PS_Tonemap.
pub(crate) fn roles(stage: &str, container: &[u8]) -> (bool, bool) {
    let Some(name) = program_name(container) else { return (false, false) };
    let cull = matches!(stage, "compute" | "pixel") && in_chain(name);
    let shadow = stage != "compute" && bare(name).contains("Shadow");
    (cull, shadow)
}

/// Cached cascades can retain a missing caster for many frames. Based on
/// SousaTrashBin/larp 908203b via vodka-rdna 35afbfb.
pub(crate) fn shadow_wait() -> bool {
    static WAIT: OnceLock<bool> = OnceLock::new();
    *WAIT.get_or_init(|| crate::enabled_by_default("LARP_SHADOW_WAIT"))
}

/// `LARP_CULL_FIRST` (on by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::enabled_by_default("LARP_CULL_FIRST");
        tracing::info!(on, "culling: the title's culling chain waits for its pipelines and is never skipped (LARP_CULL_FIRST)");
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_read_from_the_container() {
        assert_eq!(
            program_name(b"\0\x01billboard_nobump:CS_RaytracingResolve_a56bfb9c_Wrapped\0"),
            Some("billboard_nobump:CS_RaytracingResolve_a56bfb9c")
        );
        assert_eq!(program_name(b"nothing here"), None);
    }

    #[test]
    fn the_chain_is_known_by_name() {
        for n in [
            "g:CS_InitDepthPyramid3x3_0123abcd",
            "CS_DepthPyramid4",
            "PS_DownsampleMinDepth",
            "CS_InitBatchCullDispatchArgs",
            "CS_BatchCullInitArgs",
            "CS_InitTotalCulledMeshlets",
            "CS_ClearCulledMeshletOffsets",
            "CS_AllocBatchCSCullOutput",
            "x:CS_BatchCullMeshlets_Prev_deadbeef",
            "CS_Tree_BatchCull",
            "CS_Visibility",
            "CS_CullMaskPass",
        ] {
            assert!(in_chain(n), "{n}");
        }
        for n in ["CS_LodBlend", "CS_RaytracingResolve", "PS_Visibility2", "CS_Tonemap_0123abcd"] {
            assert!(!in_chain(n), "{n}");
        }
        let cull = b"a:CS_Tree_BatchCull_0123abcd_Wrapped";
        assert_eq!(roles("compute", cull), (true, false));
        assert_eq!(roles("vertex", cull), (false, false));
    }

    #[test]
    fn cached_shadow_draws_are_distinct_from_culling_and_regular_geometry() {
        assert_eq!(roles("mesh", b"g:MS_VS_CascadeShadows_draw_12345678_Wrapped"), (false, true));
        assert_eq!(roles("pixel", b"PS_LocalShadow_Wrapped"), (false, true));
        assert_eq!(roles("pixel", b"Shadow:PS_Tonemap_Wrapped"), (false, false));
        assert_eq!(roles("compute", b"CS_Shadow_Wrapped"), (false, false));
        assert_eq!(roles("vertex", b"no name"), (false, false));
    }
}
