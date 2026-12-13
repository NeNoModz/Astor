//! Limits for released textures that can be reused without another upload.
//! These are ceilings, not allocations. Live textures never enter this budget.

const MIB: u64 = 1 << 20;

pub(super) fn kept_limit(target: u64, cap: Option<u64>) -> u64 {
    cap.unwrap_or_else(|| (target / 24).clamp(128 * MIB, 512 * MIB))
}

/// Grow only with ample headroom beyond the normal streaming reserve.
/// A separate exit threshold keeps the extra textures themselves from
/// immediately triggering eviction. Never expand under streaming pressure.
pub(super) fn adaptive_limit(
    target: u64,
    spare: u64,
    pressure: u32,
    previous: u64,
    cap: Option<u64>,
) -> u64 {
    let base = kept_limit(target, cap);
    if cap.is_some() || pressure != 0 || spare < 512 * MIB {
        return base;
    }
    // Above a 10 GiB target allow another 128 MiB per GiB, up to 1 GiB total.
    let ceiling = (base + target.saturating_sub(10 * 1024 * MIB) / 8).min(1024 * MIB);
    if spare >= 1024 * MIB + (ceiling - base) {
        ceiling
    } else {
        previous.clamp(base, ceiling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_cards_and_user_limits_keep_the_original_policy() {
        let room = 4096 * MIB;
        assert_eq!(adaptive_limit(7680 * MIB, room, 0, 0, None), 320 * MIB);
        for cap in [0, 256 * MIB, 2048 * MIB] {
            assert_eq!(adaptive_limit(15 << 30, room, 0, 0, Some(cap)), cap);
            assert_eq!(adaptive_limit(15 << 30, 0, 1, room, Some(cap)), cap);
        }
    }

    #[test]
    fn cache_has_distinct_entry_and_exit_thresholds() {
        let target = 15 << 30;
        let base = 512 * MIB;
        let high = 1024 * MIB;
        let limit = |room, old| adaptive_limit(target, room, 0, old, None);
        assert_eq!(limit(1536 * MIB - 1, base), base);
        assert_eq!(limit(1536 * MIB, base), high);
        assert_eq!(limit(1024 * MIB, high), high);
        assert_eq!(limit(512 * MIB - 1, high), base);
        assert_eq!(limit(1024 * MIB, base), base);
        assert_eq!(adaptive_limit(target, 4096 * MIB, 1, high, None), base);
    }

    #[test]
    fn falling_budget_clamps_previous_limit_without_overflow() {
        assert_eq!(adaptive_limit(u64::MAX, u64::MAX, 0, 0, None), 1024 * MIB);
        assert_eq!(
            adaptive_limit(12 << 30, 800 * MIB, 0, 1024 * MIB, None),
            768 * MIB
        );
        assert_eq!(adaptive_limit(0, 0, 0, 1024 * MIB, None), 128 * MIB);
    }
}
