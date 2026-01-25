// PlumeSplat Material Extension Shader
// Extends StandardMaterial to add texture array splatting with triplanar mapping
// Uses Bevy's PBR lighting system for proper multi-light support and shadows

#import bevy_pbr::{
    mesh_functions,
    forward_io::{VertexOutput, FragmentOutput},
    view_transformations::position_world_to_clip,
    pbr_types::{PbrInput, pbr_input_new, STANDARD_MATERIAL_FLAGS_UNLIT_BIT},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::view,
    mesh_bindings::mesh,
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
}

#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput as PrepassVertexOutput, FragmentOutput as PrepassFragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#endif

// Extension bindings - using bindless/shader_defs compatible syntax
@group(#{MATERIAL_BIND_GROUP}) @binding(100) var albedo_array: texture_2d_array<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var albedo_array_sampler: sampler;

struct PlumeSplatSettings {
    uv_scale: f32,
    triplanar_sharpness: f32,
    height_blend_sharpness: f32,
    blend_offset: f32,
    blend_exponent: f32,
    flags: u32,
}

// Flag constants - must match Rust definitions in material.rs
const FLAG_HAS_NORMALS: u32 = 1u;
const FLAG_HAS_PBR: u32 = 2u;
const FLAG_DISABLE_MULTISCALE: u32 = 4u;
const FLAG_DISABLE_STOCHASTIC: u32 = 8u;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var<uniform> settings: PlumeSplatSettings;

// Normal map array (optional - bound when available)
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var normal_array: texture_2d_array<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var normal_array_sampler: sampler;

// PBR packed texture array: R=Metallic, G=Roughness, B=AO, A=Height (optional)
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var pbr_array: texture_2d_array<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(106) var pbr_array_sampler: sampler;

// Extended vertex output with our custom material data
struct PlumeSplatVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
#ifdef VERTEX_TANGENTS
    @location(4) world_tangent: vec4<f32>,
#endif
    // Custom attributes for material splatting (using high location numbers to avoid conflicts)
    @location(10) @interpolate(flat) material_indices: u32,
    // Weights unpacked to vec4<f32> for proper interpolation
    @location(11) material_weights: vec4<f32>,
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    @location(6) @interpolate(flat) instance_index: u32,
#endif
}

// Unpack 4 u8 values from a u32
fn unpack_u8x4(packed: u32) -> vec4<u32> {
    return vec4<u32>(
        packed & 0xFFu,
        (packed >> 8u) & 0xFFu,
        (packed >> 16u) & 0xFFu,
        (packed >> 24u) & 0xFFu
    );
}

// Hash function for stochastic tiling
fn hash2(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

// Stochastic tiling - samples texture at 3 random offsets and blends based on proximity
// This breaks up visible tiling patterns
fn sample_stochastic(
    tex: texture_2d_array<f32>,
    tex_sampler: sampler,
    uv: vec2<f32>,
    layer: i32,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>
) -> vec4<f32> {
    // Get integer tile coordinate
    let tile = floor(uv);
    let f = fract(uv);
    
    // Sample from 3 nearby tiles with random offsets
    var color = vec4<f32>(0.0);
    var total_weight = 0.0;
    
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let offset = vec2<f32>(f32(i), f32(j));
            let tile_pos = tile + offset;
            
            // Random offset for this tile (0-1 range)
            let rand = hash2(tile_pos);
            
            // Offset UV within tile
            let offset_uv = uv + rand;
            
            // Weight based on distance from tile center (smooth falloff)
            let dist = f - offset + 0.5;
            let weight = max(0.0, 1.0 - dot(dist, dist) * 2.0);
            
            if weight > 0.001 {
                color += textureSampleGrad(tex, tex_sampler, offset_uv, layer, ddx_uv, ddy_uv) * weight;
                total_weight += weight;
            }
        }
    }
    
    return color / max(total_weight, 0.001);
}

// Compute triplanar blend weights from world normal
// Uses squared weights for smoother falloff, then applies sharpness
fn triplanar_weights(world_normal: vec3<f32>, sharpness: f32) -> vec3<f32> {
    // Square the absolute normal components for initial weights
    var weights = world_normal * world_normal;
    
    // Apply additional sharpness power if needed
    if sharpness > 1.0 {
        weights = pow(weights, vec3<f32>(sharpness * 0.5));
    }
    
    // Normalize
    let sum = weights.x + weights.y + weights.z;
    return weights / max(sum, 0.0001);
}

// Sample at a single scale with triplanar + stochastic
fn sample_triplanar_single_scale(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    layer: i32,
    uv_scale: f32,
    sharpness: f32
) -> vec4<f32> {
    let weights = triplanar_weights(world_normal, sharpness);
    let scaled_pos = world_pos * uv_scale;

    // X projection: YZ plane (for surfaces facing +/- X)
    let uv_x = scaled_pos.yz;
    // Y projection: XZ plane (for surfaces facing +/- Y) - main terrain projection
    let uv_y = scaled_pos.xz;
    // Z projection: XY plane (for surfaces facing +/- Z)
    let uv_z = scaled_pos.xy;

    // Compute smooth derivatives from world position (these are continuous across triangles)
    let dpdx_pos = dpdx(scaled_pos);
    let dpdy_pos = dpdy(scaled_pos);

    // Derive UV gradients from world position gradients
    let ddx_x = dpdx_pos.yz;
    let ddy_x = dpdy_pos.yz;
    let ddx_y = dpdx_pos.xz;
    let ddy_y = dpdy_pos.xz;
    let ddx_z = dpdx_pos.xy;
    let ddy_z = dpdy_pos.xy;

    // Check if stochastic tiling is disabled for performance
    let use_stochastic = (settings.flags & FLAG_DISABLE_STOCHASTIC) == 0u;

    var sample_x: vec4<f32>;
    var sample_y: vec4<f32>;
    var sample_z: vec4<f32>;

    if use_stochastic {
        // High quality: stochastic tiling to break up repetition patterns
        sample_x = sample_stochastic(albedo_array, albedo_array_sampler, uv_x, layer, ddx_x, ddy_x);
        sample_y = sample_stochastic(albedo_array, albedo_array_sampler, uv_y, layer, ddx_y, ddy_y);
        sample_z = sample_stochastic(albedo_array, albedo_array_sampler, uv_z, layer, ddx_z, ddy_z);
    } else {
        // Low quality: direct sampling (faster but may show repetition)
        sample_x = textureSampleGrad(albedo_array, albedo_array_sampler, uv_x, layer, ddx_x, ddy_x);
        sample_y = textureSampleGrad(albedo_array, albedo_array_sampler, uv_y, layer, ddx_y, ddy_y);
        sample_z = textureSampleGrad(albedo_array, albedo_array_sampler, uv_z, layer, ddx_z, ddy_z);
    }

    return sample_x * weights.x + sample_y * weights.y + sample_z * weights.z;
}

// Sample texture array using triplanar projection with optional multi-scale blending
// When enabled, blends 3 different scales to break up visible repetition
fn sample_triplanar(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    layer: i32,
    uv_scale: f32,
    sharpness: f32
) -> vec4<f32> {
    // Check if multi-scale is disabled for performance
    let use_multiscale = (settings.flags & FLAG_DISABLE_MULTISCALE) == 0u;

    if !use_multiscale {
        // Single scale sampling - faster but may show more repetition
        return sample_triplanar_single_scale(world_pos, world_normal, layer, uv_scale, sharpness);
    }

    // Multi-scale sampling: blend 3 different scales to break up visible repetition
    let scale1 = uv_scale;        // Base scale
    let scale2 = uv_scale * 0.37; // Medium scale (use prime-ish ratio to avoid alignment)
    let scale3 = uv_scale * 0.11; // Large scale for overall variation

    let sample1 = sample_triplanar_single_scale(world_pos, world_normal, layer, scale1, sharpness);
    let sample2 = sample_triplanar_single_scale(world_pos, world_normal, layer, scale2, sharpness);
    let sample3 = sample_triplanar_single_scale(world_pos, world_normal, layer, scale3, sharpness);

    // Blend scales together
    // Use overlay-style blending: detail from small scale, color variation from large scales
    let base_color = sample3 * 0.3 + sample2 * 0.35 + sample1 * 0.35;

    // Add detail contrast from the fine scale
    let detail = sample1 - vec4<f32>(0.5);
    let final_color = base_color + detail * 0.3;

    return clamp(final_color, vec4<f32>(0.0), vec4<f32>(1.0));
}

// Height-based blending for better transitions
fn height_blend(heights: vec4<f32>, weights: vec4<f32>, sharpness: f32) -> vec4<f32> {
    if sharpness <= 0.0 {
        let sum = weights.x + weights.y + weights.z + weights.w;
        if sum > 0.0 {
            return weights / sum;
        }
        return vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    let height_weighted = heights + weights;
    let max_h = max(max(height_weighted.x, height_weighted.y),
                    max(height_weighted.z, height_weighted.w));

    var blend = max(height_weighted - max_h + sharpness, vec4<f32>(0.0));
    let sum = blend.x + blend.y + blend.z + blend.w;

    if sum > 0.0 {
        return blend / sum;
    }
    return weights;
}

// Apply blend weight adjustments (offset and exponent) for sharper material transitions
// Inspired by MegaSplat's blend weight controls
fn adjust_blend_weights(weights: vec4<f32>, offset: f32, exponent: f32) -> vec4<f32> {
    // Apply offset - subtract from all weights, reducing influence of weaker materials
    var adjusted = max(weights - vec4<f32>(offset), vec4<f32>(0.0));
    
    // Apply exponent - raise to power for sharper transitions
    // Only apply if exponent > 1.0 (exponent of 1.0 = no change)
    if exponent > 1.0 {
        adjusted = pow(adjusted, vec4<f32>(exponent));
    }
    
    // Renormalize so weights sum to 1.0
    let sum = adjusted.x + adjusted.y + adjusted.z + adjusted.w;
    if sum > 0.0 {
        return adjusted / sum;
    }
    
    // Fallback: if all weights became zero, return original normalized weights
    let orig_sum = weights.x + weights.y + weights.z + weights.w;
    if orig_sum > 0.0 {
        return weights / orig_sum;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 0.0);
}

// Decode a normal map sample from [0,1] to [-1,1] tangent space
fn decode_normal_map(sampled: vec3<f32>) -> vec3<f32> {
    // Decode from [0,1] to [-1,1]
    var decoded = sampled * 2.0 - 1.0;

    // Ensure Z component is positive (pointing outward) and normalize
    // Normal maps should have Z > 0, but handle edge cases
    decoded.z = max(decoded.z, 0.001);

    let len = length(decoded);
    if len > 0.001 {
        return decoded / len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

// Apply tangent-space normal perturbation to geometry normal using UDN blend
// This properly handles the normal map as a surface perturbation
fn apply_normal_perturbation(
    geometry_n: vec3<f32>,
    tangent_n: vec3<f32>,
    tangent_dir: vec3<f32>,
    bitangent_dir: vec3<f32>
) -> vec3<f32> {
    // Extract the XY perturbation from tangent-space normal
    // tangent_n.xy represents deviation from flat, tangent_n.z is the "up" component
    let dx = tangent_n.x;  // Perturbation along tangent
    let dy = tangent_n.y;  // Perturbation along bitangent

    // Apply perturbation to geometry normal
    // Scale the perturbation by a strength factor for controllable effect
    let strength = 1.0;
    var perturbed = geometry_n + (tangent_dir * dx + bitangent_dir * dy) * strength;

    // Normalize the result
    let len = length(perturbed);
    if len > 0.001 {
        return perturbed / len;
    }
    return geometry_n;
}

// Sample normal map with proper triplanar projection
fn sample_normal_triplanar(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    layer: i32,
    uv_scale: f32,
    sharpness: f32
) -> vec3<f32> {
    let weights = triplanar_weights(world_normal, sharpness);
    let scaled_pos = world_pos * uv_scale;

    // UVs for each projection
    let uv_x = scaled_pos.zy;  // X-facing: sample YZ plane, but flip for correct orientation
    let uv_y = scaled_pos.xz;  // Y-facing: sample XZ plane
    let uv_z = scaled_pos.xy;  // Z-facing: sample XY plane

    // Sample and decode normal maps for each projection
    let tn_x_raw = textureSample(normal_array, normal_array_sampler, uv_x, layer).rgb;
    let tn_y_raw = textureSample(normal_array, normal_array_sampler, uv_y, layer).rgb;
    let tn_z_raw = textureSample(normal_array, normal_array_sampler, uv_z, layer).rgb;

    let tn_x = decode_normal_map(tn_x_raw);
    let tn_y = decode_normal_map(tn_y_raw);
    let tn_z = decode_normal_map(tn_z_raw);

    // For each projection, define tangent frame and apply perturbation
    // The key insight: we use the perturbation (XY of tangent-space normal)
    // and apply it relative to the geometry normal

    // X projection (YZ plane): tangent=Y, bitangent=Z
    // Sign handling for correct orientation based on normal direction
    let sign_x = sign(world_normal.x + 0.0001);
    let perturbed_x = apply_normal_perturbation(
        world_normal,
        tn_x,
        vec3<f32>(0.0, sign_x, 0.0),   // tangent along Y
        vec3<f32>(0.0, 0.0, 1.0)        // bitangent along Z
    );

    // Y projection (XZ plane): tangent=X, bitangent=Z
    let sign_y = sign(world_normal.y + 0.0001);
    let perturbed_y = apply_normal_perturbation(
        world_normal,
        tn_y,
        vec3<f32>(1.0, 0.0, 0.0),       // tangent along X
        vec3<f32>(0.0, 0.0, sign_y)     // bitangent along Z
    );

    // Z projection (XY plane): tangent=X, bitangent=Y
    let sign_z = sign(world_normal.z + 0.0001);
    let perturbed_z = apply_normal_perturbation(
        world_normal,
        tn_z,
        vec3<f32>(sign_z, 0.0, 0.0),   // tangent along X
        vec3<f32>(0.0, 1.0, 0.0)        // bitangent along Y
    );

    // Blend the three projections based on triplanar weights
    var blended = perturbed_x * weights.x + perturbed_y * weights.y + perturbed_z * weights.z;

    // Final normalization
    let len = length(blended);
    if len > 0.001 {
        return blended / len;
    }
    return world_normal;
}

// Reoriented Normal Mapping (RNM) blend - better than linear blending for normals
fn blend_rnm(n1: vec3<f32>, n2: vec3<f32>) -> vec3<f32> {
    let t = n1 + vec3<f32>(0.0, 0.0, 1.0);
    let u = n2 * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize(t * dot(t, u) - u * t.z);
}

// PBR data structure
struct PbrData {
    metallic: f32,
    roughness: f32,
    ao: f32,
    height: f32,
}

// Sample PBR texture directly (no stochastic tiling for PBR data)
fn sample_pbr_direct(
    uv: vec2<f32>,
    layer: i32,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>
) -> PbrData {
    let pbr = textureSampleGrad(pbr_array, pbr_array_sampler, uv, layer, ddx_uv, ddy_uv);
    return PbrData(pbr.r, pbr.g, pbr.b, pbr.a);
}

// Sample PBR at single scale with triplanar projection
fn sample_pbr_triplanar_single_scale(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    layer: i32,
    uv_scale: f32,
    sharpness: f32
) -> PbrData {
    let weights = triplanar_weights(world_normal, sharpness);
    let scaled_pos = world_pos * uv_scale;

    let uv_x = scaled_pos.yz;
    let uv_y = scaled_pos.xz;
    let uv_z = scaled_pos.xy;

    let dpdx_pos = dpdx(scaled_pos);
    let dpdy_pos = dpdy(scaled_pos);
    
    let ddx_x = dpdx_pos.yz;
    let ddy_x = dpdy_pos.yz;
    let ddx_y = dpdx_pos.xz;
    let ddy_y = dpdy_pos.xz;
    let ddx_z = dpdx_pos.xy;
    let ddy_z = dpdy_pos.xy;

    let pbr_x = sample_pbr_direct(uv_x, layer, ddx_x, ddy_x);
    let pbr_y = sample_pbr_direct(uv_y, layer, ddx_y, ddy_y);
    let pbr_z = sample_pbr_direct(uv_z, layer, ddx_z, ddy_z);

    // Blend PBR values based on triplanar weights
    return PbrData(
        pbr_x.metallic * weights.x + pbr_y.metallic * weights.y + pbr_z.metallic * weights.z,
        pbr_x.roughness * weights.x + pbr_y.roughness * weights.y + pbr_z.roughness * weights.z,
        pbr_x.ao * weights.x + pbr_y.ao * weights.y + pbr_z.ao * weights.z,
        pbr_x.height * weights.x + pbr_y.height * weights.y + pbr_z.height * weights.z
    );
}

// Sample PBR textures with triplanar projection
fn sample_pbr_triplanar(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    layer: i32,
    uv_scale: f32,
    sharpness: f32
) -> PbrData {
    return sample_pbr_triplanar_single_scale(world_pos, world_normal, layer, uv_scale, sharpness);
}

@vertex
fn vertex(
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
#ifdef VERTEX_UVS
    @location(2) uv: vec2<f32>,
#endif
#ifdef VERTEX_TANGENTS
    @location(3) tangent: vec4<f32>,
#endif
    @location(10) material_indices: u32,
    @location(11) material_weights: u32,
) -> PlumeSplatVertexOutput {
    var out: PlumeSplatVertexOutput;

    let world_from_local = mesh_functions::get_world_from_local(instance_index);
    let world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(position, 1.0));

    out.position = position_world_to_clip(world_position.xyz);
    out.world_position = world_position;
    out.world_normal = mesh_functions::mesh_normal_local_to_world(normal, instance_index);

    // UV is optional - triplanar mapping uses world position instead
#ifdef VERTEX_UVS
    out.uv = uv;
#else
    out.uv = vec2<f32>(0.0);
#endif

#ifdef VERTEX_TANGENTS
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, tangent, instance_index);
#endif

    out.material_indices = material_indices;
    
    // Unpack weights to vec4<f32> for proper interpolation across the triangle
    let raw_weights = unpack_u8x4(material_weights);
    out.material_weights = vec4<f32>(raw_weights) / 255.0;

#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = instance_index;
#endif

    return out;
}

@fragment
fn fragment(
    in: PlumeSplatVertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    // Get world position and normal for triplanar
    let world_pos = in.world_position.xyz;
    var geometry_normal = normalize(in.world_normal);

    // Handle back faces
    if !is_front {
        geometry_normal = -geometry_normal;
    }

    // Unpack material indices (flat interpolated - same for whole triangle)
    let indices = unpack_u8x4(in.material_indices);
    let idx0 = i32(indices.x);
    let idx1 = i32(indices.y);
    let idx2 = i32(indices.z);
    let idx3 = i32(indices.w);

    // Weights are already unpacked in vertex shader and properly interpolated
    var weights = in.material_weights;

    // Normalize weights
    let sum = weights.x + weights.y + weights.z + weights.w;
    if sum > 0.0 {
        weights = weights / sum;
    }
    
    // Apply blend weight adjustments (offset and exponent) for sharper transitions
    weights = adjust_blend_weights(weights, settings.blend_offset, settings.blend_exponent);

    // Full terrain rendering with material blending
    let uv_scale = settings.uv_scale;
    let sharpness = settings.triplanar_sharpness;
    
    // Sample each material layer (albedo)
    let albedo0 = sample_triplanar(world_pos, geometry_normal, idx0, uv_scale, sharpness);
    let albedo1 = sample_triplanar(world_pos, geometry_normal, idx1, uv_scale, sharpness);
    let albedo2 = sample_triplanar(world_pos, geometry_normal, idx2, uv_scale, sharpness);
    let albedo3 = sample_triplanar(world_pos, geometry_normal, idx3, uv_scale, sharpness);

    // Optional height-based blending (applied after offset/exponent)
    if settings.height_blend_sharpness > 0.0 {
        let heights = vec4<f32>(albedo0.a, albedo1.a, albedo2.a, albedo3.a);
        weights = height_blend(heights, weights, settings.height_blend_sharpness);
    }

    // Blend final albedo
    let final_albedo = albedo0 * weights.x + albedo1 * weights.y +
                       albedo2 * weights.z + albedo3 * weights.w;

    // Normal mapping - sample normals OUTSIDE of control flow to avoid GPU issues
    // textureSample must be called uniformly, so we always sample even if flag is false
    var final_normal = geometry_normal;
    let has_normal_maps = (settings.flags & FLAG_HAS_NORMALS) != 0u;

    // Always sample to avoid non-uniform control flow issues with textureSample
    let normal0 = sample_normal_triplanar(world_pos, geometry_normal, idx0, uv_scale, sharpness);
    let normal1 = sample_normal_triplanar(world_pos, geometry_normal, idx1, uv_scale, sharpness);
    let normal2 = sample_normal_triplanar(world_pos, geometry_normal, idx2, uv_scale, sharpness);
    let normal3 = sample_normal_triplanar(world_pos, geometry_normal, idx3, uv_scale, sharpness);

    if has_normal_maps {
        // Blend world-space normals based on material weights
        var blended_normal = normal0 * weights.x + normal1 * weights.y +
                             normal2 * weights.z + normal3 * weights.w;

        // Safety: ensure the normal has non-zero length before normalizing
        let normal_length = length(blended_normal);
        if normal_length > 0.0001 {
            final_normal = blended_normal / normal_length;
        }
    }

    // Safety: ensure final normal is valid (should always be, but just in case)
    let final_normal_length = length(final_normal);
    if final_normal_length < 0.0001 {
        final_normal = vec3<f32>(0.0, 1.0, 0.0); // Fallback to up
    } else {
        final_normal = final_normal / final_normal_length;
    }
    
    // PBR values - use textures if available, otherwise sensible terrain defaults
#ifdef PLUMESPLATEXTENSION_PBR_ARRAY_TEXTURE
    let pbr0 = sample_pbr_triplanar(world_pos, geometry_normal, idx0, uv_scale, sharpness);
    let pbr1 = sample_pbr_triplanar(world_pos, geometry_normal, idx1, uv_scale, sharpness);
    let pbr2 = sample_pbr_triplanar(world_pos, geometry_normal, idx2, uv_scale, sharpness);
    let pbr3 = sample_pbr_triplanar(world_pos, geometry_normal, idx3, uv_scale, sharpness);

    var final_metallic = pbr0.metallic * weights.x + pbr1.metallic * weights.y +
                         pbr2.metallic * weights.z + pbr3.metallic * weights.w;
    var final_roughness = pbr0.roughness * weights.x + pbr1.roughness * weights.y +
                          pbr2.roughness * weights.z + pbr3.roughness * weights.w;
    var final_ao = pbr0.ao * weights.x + pbr1.ao * weights.y +
                   pbr2.ao * weights.z + pbr3.ao * weights.w;

    // Clamp roughness to sensible range
    final_roughness = max(final_roughness, 0.089);
#else
    // No PBR textures - use matte terrain defaults
    var final_metallic = 0.0;       // Terrain is dielectric (non-metallic)
    var final_roughness = 0.9;      // Very rough/matte for natural surfaces
    var final_ao = 1.0;             // No ambient occlusion
#endif
    
    // Construct PbrInput for Bevy's lighting system
    var pbr_input = pbr_input_new();

    // Set mesh flags for shadow receiving - CRITICAL for shadows to work
    // PlumeSplat terrain materials should always receive shadows
    pbr_input.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;

    // Set material properties from our splatted textures
    pbr_input.material.base_color = final_albedo;
    pbr_input.material.metallic = final_metallic;
    pbr_input.material.perceptual_roughness = max(final_roughness, 0.089); // Minimum roughness to avoid artifacts
    pbr_input.material.reflectance = vec3<f32>(0.5); // Standard dielectric reflectance

    // Set geometry data
    pbr_input.frag_coord = in.position;
    pbr_input.world_position = in.world_position;
    pbr_input.world_normal = geometry_normal;

    // N is the normal used for lighting (normal-mapped)
    pbr_input.N = final_normal;

    // V is the view direction (world space, pointing toward camera)
    pbr_input.V = normalize(view.world_position - world_pos);

    // Occlusion - use full brightness if no AO texture
    pbr_input.diffuse_occlusion = vec3<f32>(final_ao);
    pbr_input.specular_occlusion = final_ao;

    // Check if camera is orthographic
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;
    
    // Apply Bevy's PBR lighting (supports all light types, shadows, etc.)
    var out: FragmentOutput;

#ifdef PREPASS_PIPELINE
    // Deferred rendering path
    out = deferred_output(in, pbr_input);
#else
    // Forward rendering path
    out.color = apply_pbr_lighting(pbr_input);

    // Apply post-processing (fog, tonemapping, etc.)
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);

    // DEBUG: Uncomment to visualize raw normal map texture
    // let debug_uv = world_pos.xz * settings.uv_scale;
    // let raw_normal = textureSampleLevel(normal_array, normal_array_sampler, debug_uv, idx0, 0.0).rgb;
    // out.color = vec4<f32>(raw_normal, 1.0);
    // DEBUG: Check if normal maps are being used (red = yes, blue = no)
    // if has_normal_maps {
    //     out.color = vec4<f32>(1.0, 0.0, 0.0, 1.0); // RED = normal maps active
    // } else {
    //     out.color = vec4<f32>(0.0, 0.0, 1.0, 1.0); // BLUE = no normal maps
    // }
#endif

    return out;
}
