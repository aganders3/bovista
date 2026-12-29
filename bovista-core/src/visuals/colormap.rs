//! Colormap lookup table shared by the virtual-texture visuals.
//!
//! Usually a 256-entry ramp sampled by normalized intensity. For
//! `ColorMode::LabelTable` it's a table of any length indexed by integer ID.
//! Either way it is a 2D texture 256 texels wide: entry `i` lives at
//! `(i % 256, i / 256)`. (2D rather than 1D because naga's GL backend zeroes
//! the RGB of 1D Rgba8Unorm textures on NVIDIA GL 4.6.)

const WIDTH: u32 = 256;
const RAMP_BYTES: usize = WIDTH as usize * 4;

pub(crate) struct ColormapLut {
    label: &'static str,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    default_ramp: Vec<u8>,
    pending: Option<Vec<u8>>,
}

impl ColormapLut {
    /// `default_ramp` is the 256-entry RGBA8 map used until (or whenever) no
    /// valid colormap is set.
    pub fn new(device: &wgpu::Device, label: &'static str, default_ramp: Vec<u8>) -> Self {
        assert_eq!(default_ramp.len(), RAMP_BYTES);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (texture, bind_group) = Self::allocate(device, label, &layout, &sampler, 1);
        Self {
            label,
            layout,
            sampler,
            texture,
            bind_group,
            pending: Some(default_ramp.clone()),
            default_ramp,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        rows: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: WIDTH, height: rows, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        (texture, bind_group)
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout { &self.layout }
    pub fn bind_group(&self) -> &wgpu::BindGroup { &self.bind_group }

    /// Set a 256-entry RGBA8 ramp, or restore the default if it's empty.
    pub fn set_ramp(&mut self, rgba: &[u8]) -> Result<(), String> {
        self.pending = Some(match rgba.len() {
            0 => self.default_ramp.clone(),
            RAMP_BYTES => rgba.to_vec(),
            other => return Err(format!("a colormap has 256 colors of 4 bytes each, not {other} bytes")),
        });
        Ok(())
    }

    /// Set an RGBA8 table of any length, padded with transparent entries.
    pub fn set_table(&mut self, rgba: &[u8]) {
        let mut table = rgba.to_vec();
        table.resize(rgba.len().max(1).next_multiple_of(RAMP_BYTES), 0);
        self.pending = Some(table);
    }

    /// Upload a pending map. Call once per prepare, before drawing.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(data) = self.pending.take() else { return };
        let rows = ((data.len() / RAMP_BYTES) as u32).min(device.limits().max_texture_dimension_2d);
        if rows != self.texture.height() {
            (self.texture, self.bind_group) =
                Self::allocate(device, self.label, &self.layout, &self.sampler, rows);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data[..rows as usize * RAMP_BYTES],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(RAMP_BYTES as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d { width: WIDTH, height: rows, depth_or_array_layers: 1 },
        );
    }
}
