//! Bevy plugin for PlumeSplat terrain splatting.
//!
//! This module provides the [`PlumeSplatPlugin`] which registers all necessary
//! shaders, materials, and systems with Bevy's rendering pipeline.
//!
//! # Usage
//!
//! Simply add the plugin to your Bevy app:
//!
//! ```rust,no_run
//! use bevy::prelude::*;
//! use plumesplat::PlumeSplatPlugin;
//!
//! App::new()
//!     .add_plugins(DefaultPlugins)
//!     .add_plugins(PlumeSplatPlugin)
//!     .run();
//! ```
//!
//! # What This Plugin Registers
//!
//! - **Embedded Shaders**: All WGSL shader files are embedded into the binary
//! - **Material Plugin**: Registers [`PlumeSplatMaterial`](crate::PlumeSplatMaterial)
//! - **Processing System**: Automatically converts [`PendingSplatMaterial`](crate::PendingSplatMaterial)
//!   into final materials when textures are loaded

use bevy::app::{App, Plugin, Update};
use bevy::asset::{embedded_asset, Assets, RenderAssetUsages};
use bevy::ecs::entity::Entity;
use bevy::ecs::system::{Commands, Query, ResMut};
use bevy::image::{Image, ImageSampler, ImageSamplerDescriptor, ImageAddressMode, ImageFilterMode};
use bevy::prelude::{debug, trace, warn};
use bevy::pbr::{MeshMaterial3d, MaterialPlugin};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureDataOrder, TextureFormat};

use crate::builder::PendingSplatMaterial;
use crate::material::{PlumeSplatExtension, PlumeSplatMaterial, FLAG_HAS_NORMALS, FLAG_HAS_PBR};

/// Bevy plugin that enables PlumeSplat terrain splatting.
///
/// This plugin must be added to your Bevy app to use PlumeSplat materials.
/// It handles:
///
/// - Embedding and registering WGSL shader files
/// - Registering the [`PlumeSplatMaterial`](crate::PlumeSplatMaterial) with Bevy's material system
/// - Processing [`PendingSplatMaterial`](crate::PendingSplatMaterial) components into final materials
///
/// # Example
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use plumesplat::prelude::*;
///
/// fn main() {
///     App::new()
///         .add_plugins(DefaultPlugins)
///         .add_plugins(PlumeSplatPlugin)
///         .add_systems(Startup, setup)
///         .run();
/// }
///
/// fn setup(
///     mut commands: Commands,
///     asset_server: Res<AssetServer>,
/// ) {
///     // Using the builder API (recommended)
///     let pending = SplatMaterialBuilder::new()
///         .add_layer(MaterialLayer::new(asset_server.load("grass.png")))
///         .add_layer(MaterialLayer::new(asset_server.load("dirt.png")))
///         .build();
///
///     commands.spawn((
///         Mesh3d(Handle::default()),
///         pending,
///     ));
///     // Plugin automatically creates the material when textures load!
/// }
/// ```
///
/// # Shader Files
///
/// The plugin embeds the following shader files:
///
/// - `plumesplat.wgsl` - Base shader support
/// - `plumesplat_ext.wgsl` - Main material extension shader
/// - `triplanar.wgsl` - Triplanar mapping implementation
/// - `blending.wgsl` - Material blending utilities
pub struct PlumeSplatPlugin;

impl Plugin for PlumeSplatPlugin {
    fn build(&self, app: &mut App) {
        // Embed the shader files into the binary for self-contained distribution
        embedded_asset!(app, "shaders/plumesplat.wgsl");
        embedded_asset!(app, "shaders/plumesplat_ext.wgsl");
        embedded_asset!(app, "shaders/triplanar.wgsl");
        embedded_asset!(app, "shaders/blending.wgsl");

        // Register the extended material type with Bevy's material system
        app.add_plugins(MaterialPlugin::<PlumeSplatMaterial>::default());

        // Add system to process pending materials when textures are loaded
        app.add_systems(Update, process_pending_materials);
    }
}

/// Returns the sampler descriptor used internally for PlumeSplat texture arrays.
///
/// Configuration:
/// - Repeat addressing for seamless tiling
/// - Linear filtering for smooth blending
/// - Mipmapping for quality at distance
/// - 16x anisotropic filtering
#[must_use]
pub(crate) fn recommended_sampler() -> ImageSamplerDescriptor {
    ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    }
}

/// System that processes [`PendingSplatMaterial`] components.
///
/// When all textures for a pending material are loaded, this system:
/// 1. Combines individual textures into texture arrays
/// 2. Creates the final [`PlumeSplatMaterial`]
/// 3. Removes the [`PendingSplatMaterial`] component
/// 4. Adds [`MeshMaterial3d<PlumeSplatMaterial>`] to the entity
fn process_pending_materials(
    mut commands: Commands,
    query: Query<(Entity, &PendingSplatMaterial)>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<PlumeSplatMaterial>>,
) {
    for (entity, pending) in query.iter() {
        // Check if all textures are loaded
        if !pending.is_ready(&images) {
            trace!("Entity {:?}: waiting for {} textures to load", entity, pending.total_texture_count());
            continue;
        }

        let layer_count = pending.layer_count();
        let has_normals = pending.has_normals();
        let has_pbr = pending.has_pbr();

        debug!(
            "Creating PlumeSplat material for entity {:?}: {} layers, normals={}, pbr={}",
            entity, layer_count, has_normals, has_pbr
        );

        // Combine textures into arrays
        let (albedo_array, normal_array, pbr_array) =
            combine_textures_into_arrays(pending, &mut images);

        // Create the extension
        let mut extension = PlumeSplatExtension::new(albedo_array);
        extension.settings = pending.settings;

        // Set flags based on which optional textures are provided
        let mut flags = 0u32;
        if let Some(normal) = normal_array {
            extension.normal_array = Some(normal);
            flags |= FLAG_HAS_NORMALS;
        }
        if let Some(pbr) = pbr_array {
            extension.pbr_array = Some(pbr);
            flags |= FLAG_HAS_PBR;
        }
        extension.settings.flags = flags;

        // Create the final material
        let material = PlumeSplatMaterial {
            base: pending.base_material.clone(),
            extension,
        };

        let material_handle = materials.add(material);

        // Update the entity: remove pending, add final material
        commands
            .entity(entity)
            .remove::<PendingSplatMaterial>()
            .insert(MeshMaterial3d(material_handle));

        trace!("Entity {:?}: PlumeSplat material created and attached", entity);
    }
}

/// Combines individual layer textures into texture arrays.
///
/// Returns (albedo_array, optional_normal_array, optional_pbr_array).
fn combine_textures_into_arrays(
    pending: &PendingSplatMaterial,
    images: &mut Assets<Image>,
) -> (
    bevy::asset::Handle<Image>,
    Option<bevy::asset::Handle<Image>>,
    Option<bevy::asset::Handle<Image>>,
) {
    let num_layers = pending.layer_count() as u32;
    let has_normals = pending.has_normals();
    let has_pbr = pending.has_pbr();

    // Get dimensions from first albedo texture
    let first_albedo = images
        .get(&pending.layers[0].albedo)
        .expect("is_ready() verified texture is loaded");
    let width = first_albedo.texture_descriptor.size.width;
    let height = first_albedo.texture_descriptor.size.height;

    // Create albedo array
    let albedo_array = create_texture_array(
        pending.layers.iter().map(|l| &l.albedo),
        width,
        height,
        num_layers,
        images,
    );

    // Create normal array if any layer has normals
    // Normal maps use linear format (not sRGB) to preserve vector data correctly
    let normal_array = if has_normals {
        Some(create_texture_array_with_default(
            pending.layers.iter().map(|l| l.normal.as_ref()),
            width,
            height,
            num_layers,
            images,
            [128, 128, 255, 255], // Default normal pointing up
            false, // Linear format for normal maps
            true,  // Is normal map - use special mipmap generation
        ))
    } else {
        None
    };

    // Create PBR array if any layer has PBR
    // PBR data uses linear format (not sRGB) - contains metallic, roughness, AO, height
    let pbr_array = if has_pbr {
        Some(create_texture_array_with_default(
            pending.layers.iter().map(|l| l.pbr.as_ref()),
            width,
            height,
            num_layers,
            images,
            [0, 128, 255, 128], // Default: metallic=0, roughness=0.5, ao=1.0, height=0.5
            false, // Linear format for PBR data
            false, // Not a normal map
        ))
    } else {
        None
    };

    (albedo_array, normal_array, pbr_array)
}

/// Creates a texture array from a sequence of texture handles.
fn create_texture_array<'a>(
    handles: impl Iterator<Item = &'a bevy::asset::Handle<Image>>,
    width: u32,
    height: u32,
    num_layers: u32,
    images: &mut Assets<Image>,
) -> bevy::asset::Handle<Image> {
    let handles: Vec<_> = handles.collect();
    let mip_count = calculate_mip_count(width, height);

    // Collect all layer data with mipmaps
    let mut array_data = Vec::new();

    for handle in &handles {
        let image = images
            .get(*handle)
            .expect("is_ready() verified texture is loaded");
        let layer_data = image
            .data
            .as_ref()
            .expect("loaded image should have data");

        // Generate mipmaps for this layer
        let mipmapped = generate_mipmaps(layer_data, width, height, mip_count);
        array_data.extend(mipmapped);
    }

    // Create the array image
    let array_image = Image {
        data: Some(array_data),
        texture_descriptor: bevy::render::render_resource::TextureDescriptor {
            label: Some("splat_texture_array"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: num_layers,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            usage: bevy::render::render_resource::TextureUsages::TEXTURE_BINDING
                | bevy::render::render_resource::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        sampler: ImageSampler::Descriptor(recommended_sampler()),
        texture_view_descriptor: None,
        asset_usage: RenderAssetUsages::RENDER_WORLD,
        data_order: TextureDataOrder::LayerMajor,
        copy_on_resize: false,
    };

    images.add(array_image)
}

/// Converts image data to RGBA8 format, handling various source formats.
///
/// This handles common formats like 16-bit images, RGB (no alpha), and grayscale.
/// Returns the data as RGBA8 (4 bytes per pixel) or None if the format is unsupported.
fn convert_image_to_rgba8(image: &Image) -> Option<Vec<u8>> {
    let data = image.data.as_ref()?;
    let format = image.texture_descriptor.format;
    let width = image.texture_descriptor.size.width as usize;
    let height = image.texture_descriptor.size.height as usize;
    let pixel_count = width * height;

    match format {
        // Already RGBA8 - just clone
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => {
            Some(data.clone())
        }

        // 16-bit RGBA - convert to 8-bit
        TextureFormat::Rgba16Unorm => {
            let mut result = Vec::with_capacity(pixel_count * 4);
            // Data is in little-endian u16 format
            for chunk in data.chunks(8) {
                // Read as u16 (little-endian) and convert to u8
                let r = u16::from_le_bytes([chunk[0], chunk[1]]);
                let g = u16::from_le_bytes([chunk[2], chunk[3]]);
                let b = u16::from_le_bytes([chunk[4], chunk[5]]);
                let a = u16::from_le_bytes([chunk[6], chunk[7]]);
                result.push((r >> 8) as u8);
                result.push((g >> 8) as u8);
                result.push((b >> 8) as u8);
                result.push((a >> 8) as u8);
            }
            Some(result)
        }

        // 8-bit grayscale - expand to RGBA
        TextureFormat::R8Unorm => {
            let mut result = Vec::with_capacity(pixel_count * 4);
            for &v in data.iter() {
                result.push(v);
                result.push(v);
                result.push(v);
                result.push(255);
            }
            Some(result)
        }

        // 16-bit grayscale - convert and expand to RGBA
        TextureFormat::R16Unorm => {
            let mut result = Vec::with_capacity(pixel_count * 4);
            for chunk in data.chunks(2) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v8 = (v >> 8) as u8;
                result.push(v8);
                result.push(v8);
                result.push(v8);
                result.push(255);
            }
            Some(result)
        }

        // Unsupported format
        other => {
            warn!(
                "Unsupported texture format {:?} - expected RGBA8, RGBA16, R8, or R16. \
                Please convert your textures to a supported format.",
                other
            );
            None
        }
    }
}

/// Creates a texture array where missing textures are filled with a default color.
///
/// # Arguments
/// * `is_srgb` - If true, creates texture with sRGB format (for albedo/color).
///               If false, creates linear format (for normals, PBR data).
/// * `is_normal_map` - If true, uses special mipmap generation with renormalization.
fn create_texture_array_with_default<'a>(
    handles: impl Iterator<Item = Option<&'a bevy::asset::Handle<Image>>>,
    width: u32,
    height: u32,
    num_layers: u32,
    images: &mut Assets<Image>,
    default_color: [u8; 4],
    is_srgb: bool,
    is_normal_map: bool,
) -> bevy::asset::Handle<Image> {
    let handles: Vec<_> = handles.collect();
    let mip_count = calculate_mip_count(width, height);

    // Create default texture data
    let default_data: Vec<u8> = (0..(width * height))
        .flat_map(|_| default_color)
        .collect();

    // Collect all layer data with mipmaps
    let mut array_data = Vec::new();

    for maybe_handle in &handles {
        let layer_data = if let Some(handle) = maybe_handle {
            let image = images
                .get(*handle)
                .expect("is_ready() verified texture is loaded");
            let format = image.texture_descriptor.format;

            // Convert to RGBA8 format, handling 16-bit and other formats
            match convert_image_to_rgba8(image) {
                Some(data) => {
                    // Log conversion for non-standard formats
                    if !matches!(format, TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb) {
                        debug!("Converted texture from {:?} to RGBA8", format);
                    }
                    data
                }
                None => {
                    warn!("Failed to convert texture format {:?} to RGBA8, using default color", format);
                    default_data.clone()
                }
            }
        } else {
            default_data.clone()
        };

        // Generate mipmaps for this layer
        let mipmapped = if is_normal_map {
            generate_mipmaps_normal(&layer_data, width, height, mip_count)
        } else {
            generate_mipmaps(&layer_data, width, height, mip_count)
        };
        array_data.extend(mipmapped);
    }

    // Create the array image
    // Use appropriate format: sRGB for color data, linear for normals/PBR
    let format = if is_srgb {
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb
    } else {
        bevy::render::render_resource::TextureFormat::Rgba8Unorm
    };

    let array_image = Image {
        data: Some(array_data),
        texture_descriptor: bevy::render::render_resource::TextureDescriptor {
            label: Some("splat_texture_array"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: num_layers,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: bevy::render::render_resource::TextureUsages::TEXTURE_BINDING
                | bevy::render::render_resource::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        sampler: ImageSampler::Descriptor(recommended_sampler()),
        texture_view_descriptor: None,
        asset_usage: RenderAssetUsages::RENDER_WORLD,
        data_order: TextureDataOrder::LayerMajor,
        copy_on_resize: false,
    };

    images.add(array_image)
}

/// Calculates the number of mip levels for a texture.
fn calculate_mip_count(width: u32, height: u32) -> u32 {
    (width.min(height) as f32).log2().floor() as u32 + 1
}

/// Generates mipmaps for a single texture layer.
fn generate_mipmaps(data: &[u8], width: u32, height: u32, mip_count: u32) -> Vec<u8> {
    generate_mipmaps_internal(data, width, height, mip_count, false)
}

/// Generates mipmaps for a normal map with proper renormalization.
fn generate_mipmaps_normal(data: &[u8], width: u32, height: u32, mip_count: u32) -> Vec<u8> {
    generate_mipmaps_internal(data, width, height, mip_count, true)
}

/// Internal mipmap generation with optional normal map handling.
fn generate_mipmaps_internal(
    data: &[u8],
    width: u32,
    height: u32,
    mip_count: u32,
    is_normal_map: bool,
) -> Vec<u8> {
    let mut result = Vec::new();
    let mut current_data = data.to_vec();
    let mut current_width = width;
    let mut current_height = height;

    for mip in 0..mip_count {
        result.extend_from_slice(&current_data);

        if mip < mip_count - 1 {
            let next_width = (current_width / 2).max(1);
            let next_height = (current_height / 2).max(1);

            current_data = if is_normal_map {
                downsample_normal_map(
                    &current_data,
                    current_width,
                    current_height,
                    next_width,
                    next_height,
                )
            } else {
                downsample_rgba(
                    &current_data,
                    current_width,
                    current_height,
                    next_width,
                    next_height,
                )
            };

            current_width = next_width;
            current_height = next_height;
        }
    }

    result
}

/// Downsamples an RGBA image using box filtering.
fn downsample_rgba(
    src: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Vec<u8> {
    let mut dst = vec![0u8; (dst_width * dst_height * 4) as usize];

    for dy in 0..dst_height {
        for dx in 0..dst_width {
            let sx = dx * 2;
            let sy = dy * 2;

            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let mut a = 0u32;
            let mut count = 0u32;

            for oy in 0..2 {
                for ox in 0..2 {
                    let px = (sx + ox).min(src_width - 1);
                    let py = (sy + oy).min(src_height - 1);
                    let idx = ((py * src_width + px) * 4) as usize;

                    r += src[idx] as u32;
                    g += src[idx + 1] as u32;
                    b += src[idx + 2] as u32;
                    a += src[idx + 3] as u32;
                    count += 1;
                }
            }

            let dst_idx = ((dy * dst_width + dx) * 4) as usize;
            dst[dst_idx] = (r / count) as u8;
            dst[dst_idx + 1] = (g / count) as u8;
            dst[dst_idx + 2] = (b / count) as u8;
            dst[dst_idx + 3] = (a / count) as u8;
        }
    }

    dst
}

/// Downsamples a normal map with proper renormalization.
/// Normal maps encode vectors where (128,128,255) = (0,0,1) flat normal.
fn downsample_normal_map(
    src: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Vec<u8> {
    let mut dst = vec![0u8; (dst_width * dst_height * 4) as usize];

    for dy in 0..dst_height {
        for dx in 0..dst_width {
            let sx = dx * 2;
            let sy = dy * 2;

            // Accumulate decoded normals
            let mut nx = 0.0f32;
            let mut ny = 0.0f32;
            let mut nz = 0.0f32;
            let mut a = 0u32;

            for oy in 0..2 {
                for ox in 0..2 {
                    let px = (sx + ox).min(src_width - 1);
                    let py = (sy + oy).min(src_height - 1);
                    let idx = ((py * src_width + px) * 4) as usize;

                    // Decode from [0,255] to [-1,1]
                    nx += (src[idx] as f32 / 127.5) - 1.0;
                    ny += (src[idx + 1] as f32 / 127.5) - 1.0;
                    nz += (src[idx + 2] as f32 / 127.5) - 1.0;
                    a += src[idx + 3] as u32;
                }
            }

            // Average
            nx /= 4.0;
            ny /= 4.0;
            nz /= 4.0;

            // Renormalize
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len > 0.0001 {
                nx /= len;
                ny /= len;
                nz /= len;
            } else {
                // Default to flat normal
                nx = 0.0;
                ny = 0.0;
                nz = 1.0;
            }

            // Encode back to [0,255]
            let dst_idx = ((dy * dst_width + dx) * 4) as usize;
            dst[dst_idx] = ((nx + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            dst[dst_idx + 1] = ((ny + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            dst[dst_idx + 2] = ((nz + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            dst[dst_idx + 3] = (a / 4) as u8;
        }
    }

    dst
}
