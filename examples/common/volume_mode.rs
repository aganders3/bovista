//! The ways to render a volume that the native examples offer as `--mode`.

use bovista::{SurfaceColor, VolumeDebug, VolumeRendering};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VolumeMode {
    Direct,
    Mip,
    Minip,
    Average,
    Iso,
}

/// What the modes can be adjusted with. Each uses only its own.
pub struct VolumeSettings {
    /// Direct
    pub density_scale: f32,
    /// Direct
    pub debug: Option<VolumeDebug>,
    /// Mip
    pub attenuation: f32,
    /// Iso
    pub iso_threshold: f32,
}

impl VolumeMode {
    /// From `--mode`. Exits if there's no such mode, as for flags that don't exist.
    pub fn from_flag(flag: Option<&str>) -> Self {
        match flag {
            None | Some("direct") => Self::Direct,
            Some("mip") => Self::Mip,
            Some("minip") => Self::Minip,
            Some("average") => Self::Average,
            Some("iso" | "isosurface") => Self::Iso,
            Some(other) => {
                eprintln!("error: unknown mode {other:?}");
                eprintln!("known modes: direct, mip, minip, average, iso");
                std::process::exit(2);
            }
        }
    }

    pub fn rendering(self, settings: &VolumeSettings) -> VolumeRendering {
        match self {
            Self::Direct => VolumeRendering::Translucent {
                density_scale: settings.density_scale,
                early_exit_alpha: VolumeRendering::DEFAULT_EARLY_EXIT_ALPHA,
                debug: settings.debug,
            },
            Self::Mip => VolumeRendering::Mip { attenuation: settings.attenuation, colormap_alpha: false },
            Self::Minip => VolumeRendering::Minip { colormap_alpha: false },
            Self::Average => VolumeRendering::Average { colormap_alpha: false },
            Self::Iso => VolumeRendering::Iso { threshold: settings.iso_threshold, color: SurfaceColor::WHITE },
        }
    }
}

/// A density with which opacity looks the same whatever the voxels measure.
pub fn base_density(voxel_size: (f32, f32, f32)) -> f32 {
    0.5 / voxel_size.0.min(voxel_size.1).min(voxel_size.2).max(1e-9)
}
