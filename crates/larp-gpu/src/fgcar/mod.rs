//! Fixes for FSR 3.1 frame generation, each swapping one of AMD's passes for a
//! patched build ([`swap`]):
//!
//! - `LARP_FG_CAR_FIX`: in a chase camera the car stays still on screen while
//!   the road streams under it, and AMD's generator drags the car's colour
//!   across the road. [`mask`] marks the car each frame and hands the mark to
//!   our disocclusion pass in the distortion field; road the car hid in one
//!   real frame then takes its colour from the other.
//! - `LARP_FG_CAR_SHADOW` (with the car fix): the shadow stays with the car
//!   while the road moves, so its edge is drawn twice. Our interpolation pass
//!   leans toward the real frames where they disagree next to the car.
//! - `LARP_FG_EDGE_FIX`: a screen-edge fade, against the smeared band along
//!   the screen's edges while the camera moves.
//!
//! FSR 3.1's generator in the shipped DLL only; FSR 4's ML generator is left alone.

pub(crate) mod mask;
pub(crate) mod swap;

use std::sync::OnceLock;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("LARP_FG_CAR_FIX", "car fix"))
}

pub(crate) fn edge_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("LARP_FG_EDGE_FIX", "screen-edge fade"))
}

pub(crate) fn shadow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && switch("LARP_FG_CAR_SHADOW", "car fix's shadow"))
}

pub(crate) fn wanted() -> swap::Wanted {
    swap::Wanted { car: on(), edge: edge_on() }
}

fn switch(variable: &str, what: &str) -> bool {
    // Local integration: keep stock FidelityFX until explicitly selected.
    let on = std::env::var(variable)
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
    tracing::info!("FSR frame generation {what}: {}", if on { "on" } else { "off" });
    on
}

/// The field's value for a marked pixel: under half a pixel once the generator
/// scales it by the render size, so no lookup offset by it moves.
pub(crate) fn field_unit(size: [u32; 2]) -> f32 {
    0.49 / size[0].max(size[1]).max(1) as f32
}

/// One pixel in the field; the shadow's zone is 0.26 to 0.38 of it.
pub(crate) fn zone_unit(size: [u32; 2]) -> f32 {
    1.0 / size[0].max(size[1]).max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x` rounded to a half float's 10 mantissa bits (normal halves only).
    fn as_half(x: f32) -> f32 {
        assert!(x >= 6.2e-5, "below the half floats' normal range");
        f32::from_bits((x.to_bits() + 0x1000) & !0x1fff)
    }

    /// Stored as half floats, the field's levels still move no lookup
    /// (`int(field * size)`) and read apart in the patched passes.
    #[test]
    fn the_field_marks_without_moving_lookups() {
        for size in [[640, 360], [1280, 720], [1920, 1080], [1920, 1088], [2560, 1440], [3840, 2160], [4096, 4096]] {
            let unit = field_unit(size);
            let stored = as_half(unit);
            for axis in size {
                assert_eq!((stored * axis as f32) as i32, 0, "{size:?} moves a lookup");
            }
            let biggest = size[0].max(size[1]) as f32;
            assert!(stored * biggest > 0.4 && stored * biggest < 0.5, "{size:?} reads as unmarked");
            for level in [0.41, 0.43, 0.44, 0.46] {
                let strip = as_half(unit * level / 0.49) * biggest;
                assert!((strip - level).abs() < 0.002, "{size:?}: the strip's {level} reads as {strip}");
            }
            for (weight, low, high) in [(0.26, 0.25, 0.265), (0.38, 0.375, 0.39)] {
                let zone = as_half(zone_unit(size) * weight) * biggest;
                assert!(zone > low && zone < high, "{size:?}: the shadow's zone reads as {zone}");
            }
        }
    }
}
